# SPDX-License-Identifier: GPL-3.0-or-later
"""Writes the reference tables of ``MANUAL.md`` from the tables in the program.

    python docs/make_tables.py            # update MANUAL.md
    python docs/make_tables.py --check    # exit code 1 if it is not up to date

A table stands between two comments, ``<!-- table: NAME ... -->`` and ``<!-- end of table -->``.
``tests/test_docs.py`` fails when a table does not match the program any more.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scopestudio.decoders import decoder_list
from scopestudio.device.demo import SCENARIOS
from scopestudio.dsp.math_channels import FUNCTIONS, PRESETS
from scopestudio.dsp.measurements import GROUPS, REGISTRY
from scopestudio.dsp.spectrum import WINDOWS
from scopestudio.io.exporters import EXPORTERS
from scopestudio.io.presets import BUILTIN

MANUAL = Path(__file__).with_name("MANUAL.md")
_BLOCK = re.compile(r"(<!-- table: (\w+)[^>]*-->\n)(.*?)(<!-- end of table -->)", re.DOTALL)
#: Decoder options that only change the picture are left out of the table.
_MINOR_OPTIONS = {"Show single bits", "Show data as", "Show names", "Show glitches"}


def table(head: Iterable[str], rows: Iterable[Iterable[str]]) -> str:
    def line(cells: Iterable[str]) -> str:
        return "| " + " | ".join(cell.replace("|", r"\|") for cell in cells) + " |"

    head = list(head)
    return "\n".join([line(head), "|" + "---|" * len(head), *(line(row) for row in rows)])


def sentence(text: str) -> str:
    text = text.strip()
    return text if not text or text.endswith((".", ")", "?")) else f"{text}."


def measurements() -> str:
    parts = []
    for group in GROUPS:
        members = [d for d in REGISTRY.values() if d.group == group]
        rows = [(d.label, f"`{d.kind}`", d.unit or "-", sentence(d.description)) for d in members]
        parts.append(f"### {group}\n\n" + table(("Name", "Key", "Unit", "Meaning"), rows))
    return "\n\n".join(parts)


def functions() -> str:
    groups = dict.fromkeys(f.group for f in FUNCTIONS.values())
    parts = []
    for group in groups:
        rows = [(f"`{f.signature}`", sentence(f.help)) for f in FUNCTIONS.values() if f.group == group]
        parts.append(f"**{group}**\n\n" + table(("Function", "Result"), rows))
    return "\n\n".join(parts)


def math_presets() -> str:
    return table(("Preset", "Expression"), ((p.label, f"`{p.expression}`") for p in PRESETS))


def decoders() -> str:
    rows = []
    for decoder in decoder_list():
        lines = ", ".join(line.label + (" (optional)" if line.optional else "") for line in decoder.lines)
        options = ", ".join(o.label for o in decoder.options if o.label not in _MINOR_OPTIONS)
        rows.append((decoder.name, f"`{decoder.id}`", lines, options or "-"))
    return table(("Protocol", "Key", "Lines", "Options"), rows)


def windows() -> str:
    return table(("Window", "Good for"), ((w.label, sentence(w.hint)) for w in WINDOWS.values()))


def scenarios() -> str:
    return table(
        ("Group", "Example", "Shows"),
        ((s.group, s.name, sentence(s.description)) for s in SCENARIOS.values()),
    )


def presets() -> str:
    return table(("Group", "Preset", "Use"), ((p.group, p.name, sentence(p.description)) for p in BUILTIN))


def formats() -> str:
    rows = (
        (e.label, f"`{e.suffix}`", "any" if e.streams else "up to 16 M samples per trace")
        for e in EXPORTERS.values()
    )
    return table(("Format", "Ending", "Length"), rows)


TABLES: dict[str, Callable[[], str]] = {
    "measurements": measurements,
    "functions": functions,
    "math_presets": math_presets,
    "decoders": decoders,
    "windows": windows,
    "scenarios": scenarios,
    "presets": presets,
    "formats": formats,
}


def updated(text: str) -> str:
    """``text`` of the manual with fresh tables.  Raises KeyError for an unknown name."""
    return _BLOCK.sub(lambda m: f"{m[1]}\n{TABLES[m[2]]()}\n\n{m[4]}", text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="change nothing, only compare")
    args = parser.parse_args()
    old = MANUAL.read_text(encoding="utf-8")
    new = updated(old)
    if args.check:
        print("up to date" if new == old else "out of date: run python docs/make_tables.py")
        return int(new != old)
    MANUAL.write_text(new, encoding="utf-8", newline="\n")
    print(f"{MANUAL}: {len(_BLOCK.findall(new))} tables")
    return 0


if __name__ == "__main__":
    sys.exit(main())
