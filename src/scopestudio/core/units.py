# SPDX-License-Identifier: GPL-3.0-or-later
"""Formatting and parsing of values with SI prefixes."""

from __future__ import annotations

import math
import re

_PREFIXES = {
    -15: "f", -12: "p", -9: "n", -6: "\N{MICRO SIGN}", -3: "m",
    0: "", 3: "k", 6: "M", 9: "G", 12: "T",
}  # fmt: skip
_PARSE = {
    "f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "\N{MICRO SIGN}": 1e-6,
    "\N{GREEK SMALL LETTER MU}": 1e-6, "m": 1e-3, "": 1.0, "k": 1e3, "K": 1e3,
    "M": 1e6, "G": 1e9, "T": 1e12,
}  # fmt: skip
_NO_PREFIX_UNITS = {"%", "\N{DEGREE SIGN}", "dB", "dBV", "dBu", "dBm", "dBc", "bit", "bits", "div"}
_NUMBER = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*$")


def format_si(value: float | None, unit: str = "", digits: int = 4) -> str:
    """``format_si(0.00123, "V") -> "1.230 mV"`` with ``digits`` significant digits."""
    if value is None or not math.isfinite(value):
        return "---"
    if unit in _NO_PREFIX_UNITS or unit.startswith("dB"):
        return f"{_significant(value, digits)} {unit}".rstrip()
    if value == 0:
        return f"{0:.{max(digits - 1, 0)}f} {unit}".rstrip()
    exp = int(math.floor(math.log10(abs(value)) / 3) * 3)
    exp = max(-15, min(12, exp))
    # Rounding may carry into the next prefix: 999.96 mV must read 1.000 V.
    if float(f"{abs(value) / 10**exp:.{digits}g}") >= 1000 and exp < 12:
        exp += 3
    return f"{_significant(value / 10**exp, digits)} {_PREFIXES[exp]}{unit}".rstrip()


def _significant(value: float, digits: int) -> str:
    if value == 0:
        return f"{0:.{max(digits - 1, 0)}f}"
    rounded = float(f"{value:.{digits}g}")
    decimals = digits - 1 - math.floor(math.log10(abs(rounded)))
    return f"{rounded:.{max(0, decimals)}f}"


def format_compact(value: float, unit: str = "") -> str:
    """Shortest form for knob settings: ``format_compact(5e-4, "s") -> "500 µs"``."""
    if value == 0:
        return f"0 {unit}".rstrip()
    exp = int(math.floor(math.log10(abs(value)) / 3 + 1e-9) * 3)
    exp = max(-15, min(12, exp))
    return f"{value / 10**exp:.4g} {_PREFIXES[exp]}{unit}".rstrip()


def parse_si(text: str, unit: str = "") -> float:
    """Parse ``"2.5 mV"``, ``"10k"``, ``"3us"``.  Raises ValueError if not a number."""
    m = _NUMBER.match(text.replace(",", "."))
    if not m:
        raise ValueError(f"not a number: {text!r}")
    number, suffix = float(m.group(1)), m.group(2)
    if unit and suffix.endswith(unit):
        suffix = suffix[: len(suffix) - len(unit)]
    elif suffix and suffix not in _PARSE:
        # Accept a different spelling of the unit, e.g. "10 kHz" where unit is "S/s".
        suffix = suffix[0] if suffix[0] in _PARSE and len(suffix) > 1 else "?"
    suffix = suffix.strip()
    if suffix not in _PARSE:
        raise ValueError(f"unknown unit in {text!r}")
    result = number * _PARSE[suffix]
    if not math.isfinite(result):
        raise ValueError(f"not finite: {text!r}")
    return result


def step_125(value: float, steps: int, sequence: tuple[float, ...] | None = None) -> float:
    """Move ``steps`` positions in a 1-2-5 sequence (or in the given sorted sequence)."""
    if sequence:
        idx = min(range(len(sequence)), key=lambda i: abs(math.log(sequence[i] / value)))
        return sequence[max(0, min(len(sequence) - 1, idx + steps))]
    exp = math.floor(math.log10(value) + 1e-9)
    mantissa = value / 10**exp
    i = min(range(3), key=lambda k: abs((1, 2, 5)[k] - mantissa)) + 3 * exp + steps
    return float(f"{(1, 2, 5)[i % 3]}e{i // 3}")
