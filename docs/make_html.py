# SPDX-License-Identifier: GPL-3.0-or-later
"""Makes HTML files of the manual for the Start menu entry of the installed program.

    python docs/make_html.py --output dist/ScopeStudio6022/docs

Writes ``MANUAL.html``, ``SCPI.html`` and ``SCRIPTING.html``.  Every file is complete in itself: style and
pictures are inside, headings have the same anchors as on GitHub.  Links to other files of the repository
lead to GitHub.  It needs only the standard library of Python.

``packaging/windows/build.ps1`` calls it after the folder ``docs`` was copied beside the program.  The HTML
files are not part of the repository.

The converter knows the Markdown that our documents use: headings, paragraphs, lists, tables, quotes, code,
bold, italic, links, pictures and rules.  Anything else would appear as text, which ``tests/test_docs.py``
notices.
"""

from __future__ import annotations

import argparse
import base64
import html
import re
import sys
from pathlib import Path, PurePosixPath

DOCS = Path(__file__).resolve().parent
PAGES = ("MANUAL.md", "SCPI.md", "SCRIPTING.md")
REPOSITORY = "https://github.com/1rdscorp/oscilloscope"

STYLE = """
:root { color-scheme: light dark; --back: #ffffff; --side: #f3f5f8; --text: #17202c; --dim: #5b6879;
  --line: #c9d1dc; --code: #eef1f5; --accent: #0b6bcb; --warn: #a16207; }
@media (prefers-color-scheme: dark) { :root { --back: #12161c; --side: #1a2029; --text: #e6ebf2;
  --dim: #93a1b5; --line: #333e4e; --code: #1f2733; --accent: #5aafff; --warn: #fbbf24; } }
* { box-sizing: border-box; }
html { scroll-padding-top: 1rem; }
body { margin: 0; color: var(--text); background: var(--back); font: 16px/1.55 "Segoe UI", system-ui, sans-serif; }
nav { position: fixed; inset: 0 auto 0 0; width: 18rem; overflow-y: auto; padding: 1.2rem 1rem;
  background: var(--side); border-right: 1px solid var(--line); font-size: 0.9rem; }
nav ul { list-style: none; margin: 0; padding: 0; } nav ul ul { padding-left: 0.9rem; }
nav a { display: block; padding: 0.15rem 0; color: var(--text); text-decoration: none; }
nav ul ul a { color: var(--dim); } nav a:hover { color: var(--accent); }
main { margin-left: 18rem; padding: 1.5rem 2.5rem 4rem; max-width: 64rem; }
h1, h2, h3 { line-height: 1.25; } h1 { margin-top: 0; }
h2 { margin-top: 2.8rem; padding-bottom: 0.3rem; border-bottom: 1px solid var(--line); }
h3 { margin-top: 2rem; } a { color: var(--accent); }
img { max-width: 100%; height: auto; border: 1px solid var(--line); border-radius: 6px; }
code { font: 0.9em Consolas, "Cascadia Mono", monospace; background: var(--code); padding: 0.1em 0.3em;
  border-radius: 4px; }
pre { background: var(--code); padding: 0.8rem 1rem; border-radius: 6px; overflow-x: auto; }
pre code { padding: 0; background: none; }
.table { overflow-x: auto; } table { border-collapse: collapse; margin: 1rem 0; }
th, td { border: 1px solid var(--line); padding: 0.35rem 0.7rem; text-align: left; vertical-align: top; }
th { background: var(--side); }
blockquote { margin: 1rem 0; padding: 0.1rem 1rem; border-left: 4px solid var(--warn); background: var(--side); }
@media (max-width: 60rem) { nav { position: static; width: auto; max-height: 40vh; border-right: 0; }
  main { margin-left: 0; padding: 1rem; } }
@media print { nav { display: none; } main { margin: 0; max-width: none; } }
"""

_FENCE = re.compile(r"^```(\w*)\s*$")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*$")
_ITEM = re.compile(r"^(\s*)([*+-]|\d+[.)])\s+(.*)$")
_DIVIDER = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_RULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_COMMENT = re.compile(r"<!--.*?-->[ \t]*\n?", re.DOTALL)
_INLINE = re.compile(
    r"(?P<code>`+)(?P<source>.+?)(?P=code)(?!`)"
    r"|!\[(?P<alt>[^\]]*)\]\((?P<image>[^)\s]+)\)"
    r"|\[(?P<label>(?:[^\[\]]|\[[^\]]*\])+)\]\((?P<target>[^)\s]+)\)"
    r"|<(?P<auto>https?://[^>\s]+)>"
    r"|\\(?P<escaped>[\\`*_{}\[\]()#+.!|<>-])"
    r"|\*\*(?P<bold>(?:`[^`]*`|[^*]|\*(?!\*))+?)\*\*"
    r"|(?<![\w*])\*(?P<italic>[^*\s](?:[^*]*[^*\s])?)\*(?![\w*])"
)


def slug(heading: str) -> str:
    """Anchor of a heading by the rules of GitHub, which the help window of the program uses too."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def plain(text: str) -> str:
    """Inline Markdown without its marks."""

    def bare(m: re.Match[str]) -> str:
        parts = ("source", "alt", "label", "auto", "escaped", "bold", "italic")
        inner = next(m[part] for part in parts if m[part] is not None)
        return inner if m["source"] or m["auto"] or m["escaped"] else plain(inner)

    return _INLINE.sub(bare, text)


def split_row(line: str) -> list[str]:
    """Cells of a table row; ``\\|`` is a character of the text, also inside of code."""
    line = line.strip().removeprefix("|")
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    return [cell.strip().replace("\\|", "|") for cell in re.split(r"(?<!\\)\|", line)]


class Converter:
    """One document.  ``pages`` are the names of the files that are converted as well."""

    def __init__(self, folder: Path, pages: tuple[str, ...] = PAGES) -> None:
        self.folder = folder
        self.pages = pages
        self.headings: list[tuple[int, str, str]] = []  # level, text, anchor

    # -- inline ------------------------------------------------------------------------

    def link(self, target: str) -> str:
        """Address for the HTML file: anchors and converted pages stay local, the rest is on GitHub."""
        if target.startswith(("#", "http://", "https://", "mailto:")):
            return target
        path, _, anchor = target.partition("#")
        suffix = f"#{anchor}" if anchor else ""
        if path in self.pages:
            return path.removesuffix(".md") + ".html" + suffix
        full = PurePosixPath("docs")
        for part in PurePosixPath(path).parts:
            full = full.parent if part == ".." else full / part
        return f"{REPOSITORY}/blob/HEAD/{full}{suffix}"

    def image(self, target: str) -> str:
        """The picture as a data URI.  Raises OSError if it is missing."""
        if target.startswith(("http://", "https://")):
            return target
        kind = {".svg": "svg+xml", ".jpg": "jpeg"}.get(Path(target).suffix.lower(), Path(target).suffix[1:])
        data = base64.b64encode((self.folder / target).read_bytes()).decode("ascii")
        return f"data:image/{kind};base64,{data}"

    def inline(self, text: str) -> str:
        parts, end = [], 0
        for m in _INLINE.finditer(text):
            parts.append(html.escape(text[end : m.start()], quote=False))
            parts.append(self._element(m))
            end = m.end()
        return "".join(parts) + html.escape(text[end:], quote=False)

    def _element(self, m: re.Match[str]) -> str:
        if m["source"] is not None:
            return f"<code>{html.escape(m['source'].strip() or m['source'], quote=False)}</code>"
        if m["image"] is not None:
            return f'<img src="{self.image(m["image"])}" alt="{html.escape(m["alt"])}">'
        if m["target"] is not None:
            return f'<a href="{html.escape(self.link(m["target"]))}">{self.inline(m["label"])}</a>'
        if m["auto"] is not None:
            return f'<a href="{html.escape(m["auto"])}">{html.escape(m["auto"])}</a>'
        if m["escaped"] is not None:
            return html.escape(m["escaped"])
        if m["bold"] is not None:
            return f"<strong>{self.inline(m['bold'])}</strong>"
        return f"<em>{self.inline(m['italic'])}</em>"

    # -- blocks ------------------------------------------------------------------------

    def body(self, text: str) -> str:
        return self._blocks(_COMMENT.sub("", text.replace("\r\n", "\n")).split("\n"))

    def _blocks(self, lines: list[str]) -> str:
        parts, i = [], 0
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                i += 1
            elif m := _FENCE.match(line):
                end = next((k for k in range(i + 1, len(lines)) if _FENCE.match(lines[k])), len(lines))
                parts.append(
                    f"<pre><code>{html.escape(chr(10).join(lines[i + 1 : end]), quote=False)}</code></pre>"
                )
                i = end + 1
            elif m := _HEADING.match(line):
                parts.append(self._heading(len(m[1]), m[2]))
                i += 1
            elif _RULE.match(line):
                parts.append("<hr>")
                i += 1
            elif line.lstrip().startswith(">"):
                end = self._end(lines, i, lambda s: s.lstrip().startswith(">"))
                inner = [re.sub(r"^\s*>\s?", "", s) for s in lines[i:end]]
                parts.append(f"<blockquote>{self._blocks(inner)}</blockquote>")
                i = end
            elif "|" in line and i + 1 < len(lines) and _DIVIDER.match(lines[i + 1]):
                end = self._end(lines, i + 2, lambda s: "|" in s)
                parts.append(self._table(line, lines[i + 2 : end]))
                i = end
            elif _ITEM.match(line):
                i = self._list(lines, i, parts)
            else:
                end = i + 1
                while end < len(lines) and lines[end].strip() and not self._interrupts(lines[end]):
                    end += 1
                parts.append(f"<p>{self.inline(' '.join(s.strip() for s in lines[i:end]))}</p>")
                i = end
        return "\n".join(parts)

    @staticmethod
    def _end(lines: list[str], start: int, belongs) -> int:
        return next((k for k in range(start, len(lines)) if not belongs(lines[k])), len(lines))

    @staticmethod
    def _interrupts(line: str) -> bool:
        """Whether a line ends the paragraph before it without an empty line between them."""
        item = _ITEM.match(line)
        return bool(
            _FENCE.match(line)
            or _HEADING.match(line)
            or line.startswith(">")
            or (item and (item[2] in "*+-" or item[2][:-1] == "1"))
        )

    def _heading(self, level: int, text: str) -> str:
        title = plain(text)
        anchor = name = slug(title)
        number = 0
        while anchor in {used for _, _, used in self.headings}:
            number += 1
            anchor = f"{name}-{number}"
        self.headings.append((level, title, anchor))
        return f'<h{level} id="{anchor}">{self.inline(text)}</h{level}>'

    def _table(self, head: str, rows: list[str]) -> str:
        titles = split_row(head)
        parts = ["".join(f"<th>{self.inline(cell)}</th>" for cell in titles)]
        for row in rows:
            cells = (split_row(row) + [""] * len(titles))[: len(titles)]
            parts.append("".join(f"<td>{self.inline(cell)}</td>" for cell in cells))
        return '<div class="table"><table>' + "\n".join(f"<tr>{row}</tr>" for row in parts) + "</table></div>"

    def _list(self, lines: list[str], i: int, parts: list[str]) -> int:
        """Convert the list that starts at line ``i`` and return the line after it."""
        first = _ITEM.match(lines[i])
        indent, numbered = len(first[1]), first[2][0].isdigit()
        items: list[list[str]] = []
        while i < len(lines):
            m = _ITEM.match(lines[i])
            if m and len(m[1]) == indent and m[2][0].isdigit() == numbered:
                margin = m.start(3)
                items.append([m[3]])
                i += 1
                # What is indented below the item belongs to it, and so do the lines of its paragraph.
                while i < len(lines):
                    line = lines[i]
                    deeper = len(line) - len(line.lstrip()) >= min(margin, indent + 2)
                    ends = not lines[i - 1].strip() or _ITEM.match(line) or self._interrupts(line)
                    if line.strip() and not deeper and ends:
                        break
                    items[-1].append(line[margin:] if line[:margin].isspace() else line.lstrip())
                    i += 1
            else:
                break
        tag = "ol" if numbered else "ul"
        body = []
        for item in items:
            while item and not item[-1].strip():
                item.pop()
            content = self._blocks(item)
            loose = any(not line.strip() for line in item)
            body.append(
                f"<li>{content if loose else re.sub(r'^<p>(.*?)</p>', r'\1', content, flags=re.DOTALL)}</li>"
            )
        parts.append(f"<{tag}>" + "\n".join(body) + f"</{tag}>")
        return i

    # -- page --------------------------------------------------------------------------

    def contents(self) -> str:
        """Chapters and sections as a nested list."""
        parts, open_section = ["<ul>"], False
        for level, title, anchor in self.headings:
            if level not in (2, 3):
                continue
            if level == 3 and not open_section:
                parts.append("<ul>")
            elif level == 2 and open_section:
                parts.append("</ul>")
            open_section = level == 3
            parts.append(f'<li><a href="#{anchor}">{html.escape(title)}</a></li>')
        return "\n".join([*parts, "</ul>" if open_section else "", "</ul>"])

    def page(self, text: str) -> str:
        body = self.body(text)
        title = next((title for level, title, _ in self.headings if level == 1), "Scope Studio 6022")
        return (
            '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{html.escape(title)}</title>\n<style>{STYLE}</style>\n</head>\n<body>\n"
            f'<nav aria-label="Contents">\n{self.contents()}\n</nav>\n<main>\n{body}\n</main>\n</body>\n</html>\n'
        )


def convert(source: Path, target: Path, pages: tuple[str, ...] = PAGES) -> Path:
    """Write ``source`` (Markdown) as a self-contained HTML file."""
    text = Converter(source.parent, pages).page(source.read_text(encoding="utf-8"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--output", type=Path, default=DOCS.parent / "build" / "docs", help="folder for the files"
    )
    args = parser.parse_args()
    for name in PAGES:
        path = convert(DOCS / name, args.output / Path(name).with_suffix(".html"))
        print(f"{path}  {path.stat().st_size / 1000:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
