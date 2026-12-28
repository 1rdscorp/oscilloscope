# SPDX-License-Identifier: GPL-3.0-or-later
"""Formatting and parsing of values with SI prefixes."""

from __future__ import annotations

import math
import re
from functools import lru_cache

_PREFIXES = {
    -15: "f", -12: "p", -9: "n", -6: "\N{MICRO SIGN}", -3: "m",
    0: "", 3: "k", 6: "M", 9: "G", 12: "T",
}  # fmt: skip
_PARSE = {
    "f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "\N{MICRO SIGN}": 1e-6,
    "\N{GREEK SMALL LETTER MU}": 1e-6, "m": 1e-3, "": 1.0, "k": 1e3, "K": 1e3,
    "M": 1e6, "G": 1e9, "T": 1e12,
}  # fmt: skip
#: Spellings of units.  Where one of a group is expected, all of them are accepted: "V" often
#: stands for the unit of a channel, which is A behind a current probe.
_SPELLINGS = (
    ("V", "volt", "volts", "A", "amp", "amps", "ampere", "W", "watt", "watts"),
    ("Hz", "hertz", "S/s", "Sa/s", "samples/s", "sps"),
    ("s", "sec", "second", "seconds"),
    ("\N{GREEK CAPITAL LETTER OMEGA}", "\N{OHM SIGN}", "ohm", "ohms"),
)
_, _FREQUENCY, _TIME, _ = _SPELLINGS
_DURATIONS = {"min": 60.0, "h": 3600.0, "d": 86400.0}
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
    exp = si_exponent(value, digits)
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
    if unit in _NO_PREFIX_UNITS or unit.startswith(("dB", "div")):
        return f"{value:.4g} {unit}"
    exp = si_exponent(value, 4)
    return f"{value / 10**exp:.4g} {_PREFIXES[exp]}{unit}".rstrip()


def si_exponent(value: float, digits: int = 15) -> int:
    """Power of ten of the prefix that suits ``value`` when it is shown with ``digits`` digits."""
    exp = int(math.floor(math.log10(abs(value)) / 3 + 1e-9) * 3)
    exp = max(-15, min(12, exp))
    # Rounding may carry into the next prefix: 999.96 mV must read 1.000 V.
    if float(f"{abs(value) / 10**exp:.{digits}g}") >= 1000 and exp < 12:
        exp += 3
    return exp


def si_prefix(exponent: int) -> str:
    """``3 -> "k"``, for the exponents that :func:`si_exponent` returns."""
    return _PREFIXES[exponent]


def parse_si(text: str, unit: str = "") -> float:
    """Parse ``"2.5 mV"``, ``"10k"``, ``"3us"``.  Raises ValueError if that is not possible.

    A comma is a decimal sign.  The unit may be left out or spelled differently, e.g. ``10 kHz`` or
    ``10 KSPS`` where ``S/s`` is expected, but not replaced by another quantity.  Seconds may also be
    given as ``min``, ``h`` or ``d``.  Without ``unit`` all common units are accepted.
    """
    m = _NUMBER.match(text.replace(",", "."))
    if not m:
        raise ValueError(f"not a number: {text!r}")
    factor = _suffix_factor(m.group(2), unit)
    if factor is None:
        raise ValueError(f"unknown unit in {text!r}")
    result = float(m.group(1)) * factor
    if not math.isfinite(result):
        raise ValueError(f"not finite: {text!r}")
    return result


def _suffix_factor(suffix: str, unit: str) -> float | None:
    """Factor of a prefix with or without a unit behind it, None if ``suffix`` is something else."""
    if unit and suffix.endswith(unit):
        prefix = suffix[: len(suffix) - len(unit)].strip()
        if prefix in _PARSE:
            return _PARSE[prefix]
    if suffix in _PARSE:
        return _PARSE[suffix]
    if unit in _TIME and suffix.lower() in _DURATIONS:
        return _DURATIONS[suffix.lower()]
    for spelling in _accepted_spellings(unit):
        prefix, typed = suffix[: -len(spelling)].strip(), suffix[-len(spelling) :]
        if typed.lower() != spelling.lower() or prefix not in _PARSE:
            continue
        # Who types in one case only means MHz by "mhz", and ms by "MS".
        if prefix == "m" and spelling in _FREQUENCY and typed.islower():
            return 1e6
        if prefix == "M" and spelling in _TIME and typed.isupper():
            return 1e-3
        return _PARSE[prefix]
    return None


@lru_cache
def _accepted_spellings(unit: str) -> tuple[str, ...]:
    """What may be typed where ``unit`` is expected, longest first."""
    names = {s for group in _SPELLINGS for s in group if not unit or unit in group}
    if not names:
        names = {unit}
        numerator, slash, denominator = unit.partition("/")
        if slash:  # "5 mV" and "5 mV/div" for "V/div"
            above = _accepted_spellings(numerator)
            names |= {*above, *(f"{name}/{denominator}" for name in above)}
    return tuple(sorted(names, key=len, reverse=True))


def step_125(value: float, steps: int, sequence: tuple[float, ...] | None = None) -> float:
    """Move ``steps`` positions in a 1-2-5 sequence (or in the given sorted sequence)."""
    if sequence:
        idx = min(range(len(sequence)), key=lambda i: abs(math.log(sequence[i] / value)))
        return sequence[max(0, min(len(sequence) - 1, idx + steps))]
    exp = math.floor(math.log10(value) + 1e-9)
    mantissa = value / 10**exp
    i = min(range(3), key=lambda k: abs((1, 2, 5)[k] - mantissa)) + 3 * exp + steps
    return float(f"{(1, 2, 5)[i % 3]}e{i // 3}")
