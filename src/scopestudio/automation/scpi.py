# SPDX-License-Identifier: GPL-3.0-or-later
"""Remote control with SCPI commands over TCP.

Three layers:

* :data:`GROUPS` is the command table.  The parser and ``docs/SCPI.md`` are both made from it
  (``python -m scopestudio.automation.scpi > docs/SCPI.md``), so they cannot disagree.
* :class:`ScpiSession` executes program messages for one client and keeps its status registers, error
  queue and waveform selection.  It knows nothing about sockets.
* :class:`ScpiServer` serves sessions on a TCP port, by default on this computer only.

:class:`Completion` and :func:`coerce_setting` are shared with the script API and the command line.
"""

from __future__ import annotations

import contextlib
import copy
import enum
import functools
import itertools
import json
import logging
import math
import re
import select
import socket
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, is_dataclass, replace
from typing import Any, TypeVar

import numpy as np

from scopestudio import APP_NAME, __version__
from scopestudio.core import types as T
from scopestudio.core.units import format_compact, parse_si
from scopestudio.decoders import REGISTRY as DECODERS
from scopestudio.decoders.base import Annotation, Option
from scopestudio.device.base import DeviceError, DeviceNotFound
from scopestudio.device.protocol import encode_cal_frequency
from scopestudio.device.siggen import PAIRS, SIGNALS
from scopestudio.dsp import jitter as jitter_analysis
from scopestudio.dsp.bode import measure_point
from scopestudio.dsp.filters import DESIGNS
from scopestudio.dsp.mask import Mask
from scopestudio.dsp.measurements import REGISTRY as MEASUREMENTS
from scopestudio.dsp.measurements import measure
from scopestudio.dsp.persistence import PALETTES
from scopestudio.dsp.power import IEC_CLASSES, analyze_power
from scopestudio.dsp.spectrum import UNITS as SPECTRUM_UNITS
from scopestudio.dsp.spectrum import WINDOWS, Spectrum, compute_spectrum, find_peaks, trace_quality
from scopestudio.instrument import AnalysisResult, Instrument
from scopestudio.io.paths import FileError
from scopestudio.io.presets import PresetStore
from scopestudio.io.session import dump_json, json_ready
from scopestudio.trigger.engine import level_50_percent

log = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5025
#: Longest program message.  Complete settings as JSON have about 10 kB.
MAX_MESSAGE = 1 << 20
MAX_DECODERS = 8
#: How long queries wait until a changed or stopped record has been analysed.
ANALYSIS_TIMEOUT = 20.0
#: How long they wait for a record with changed settings while running.
RECORD_TIMEOUT = 1.0

SOURCES = (*T.CHANNELS, *(f"MATH{n}" for n in range(1, 5)), *(f"REF{n}" for n in range(1, 5)))
NOT_A_NUMBER = "9.91E37"

ERRORS = {
    0: "No error",
    -101: "Invalid character",
    -102: "Syntax error",
    -104: "Data type error",
    -108: "Parameter not allowed",
    -109: "Missing parameter",
    -113: "Undefined header",
    -114: "Header suffix out of range",
    -131: "Invalid suffix",
    -151: "Invalid string data",
    -161: "Invalid block data",
    -200: "Execution error",
    -221: "Settings conflict",
    -222: "Data out of range",
    -224: "Illegal parameter value",
    -230: "Data corrupt or stale",
    -241: "Hardware missing",
    -300: "Device-specific error",
    -310: "System error",
    -350: "Queue overflow",
    -363: "Input buffer overrun",
    -410: "Query INTERRUPTED",
}


class ScpiError(Exception):
    """An error for the queue that ``SYSTem:ERRor?`` reads."""

    def __init__(self, code: int, detail: str = "") -> None:
        text = ERRORS[code] + (f";{' '.join(detail.split())}" if detail else "")
        super().__init__(text)
        self.code = code

    @property
    def status_bit(self) -> int:
        """Bit of the standard event status register that belongs to this kind of error."""
        return {1: 32, 2: 16, 3: 8, 4: 4}.get(-self.code // 100, 0)


# --------------------------------------------------------------------------------------
# Numbers and settings as text
# --------------------------------------------------------------------------------------

_NUMBER = re.compile(r"([+-]?(?:\d+\.?\d*|\.\d+)(?:E[+-]?\d+)?)\s*(.*)", re.DOTALL)
_NON_DECIMAL = {"#H": 16, "#Q": 8, "#B": 2}
_PREFIXES = {
    "": 1.0, "T": 1e12, "G": 1e9, "MA": 1e6, "K": 1e3, "M": 1e-3, "U": 1e-6, "N": 1e-9, "P": 1e-12, "F": 1e-15,
}  # fmt: skip
_UNIT_NAMES = {
    "V": ("V", "A", "W"),
    "s": ("S",),
    "Hz": ("HZ",),
    "S/s": ("SA/S", "S/S", "SPS", "HZ"),
    "ohm": ("OHM",),
    "pts": ("PTS", "SA"),
    "div": ("DIV",),
    "%": ("%", "PCT"),
    "dB": ("DBV", "DBU", "DBM", "DBC", "DB"),
}
#: Units where M means mega.  SCPI does not distinguish case, and nobody means millihertz.
_MEGA_UNITS = ("Hz", "S/s", "ohm", "pts")


def parse_number(text: str, unit: str = "") -> float:
    """A SCPI number: ``1.5``, ``2E-3``, ``500 mV``, ``10us``, ``#HFF``.  Raises ScpiError.

    Case does not matter, therefore M means milli, except for frequencies, sample rates, sample counts and
    resistances where it means mega.  MA means mega, but 5MA of a level is 5 milliampere.
    """
    text = text.strip().upper()
    if text[:2] in _NON_DECIMAL:
        try:
            return float(int(text[2:], _NON_DECIMAL[text[:2]]))
        except ValueError:
            raise ScpiError(-104, f"{text!r} is not a number") from None
    match = _NUMBER.fullmatch(text)
    if match is None:
        raise ScpiError(-104, f"{text!r} is not a number")
    suffix = match[2].replace("\N{MICRO SIGN}", "U").replace("\N{GREEK CAPITAL LETTER MU}", "U").strip()
    value = float(match[1]) * _multiplier(suffix, unit, text)
    if not math.isfinite(value):
        raise ScpiError(-222, f"{text!r} is too large")
    return _tidy(value)


def _tidy(value: float) -> float:
    """Undo the rounding error of a prefix: 200 us is 0.0002, not 0.00019999999999999998."""
    return float(f"{value:.15g}")


def _multiplier(suffix: str, unit: str, text: str) -> float:
    names = _UNIT_NAMES.get(unit, (unit.upper(),) if unit else ("V", "S", "HZ"))
    prefixes = [suffix[: -len(name)].strip() for name in names if name and suffix.endswith(name)]
    for prefix in (*prefixes, suffix):
        if prefix == "M" and (unit in _MEGA_UNITS or suffix.endswith("HZ")):
            return 1e6
        if prefix in _PREFIXES:
            return _PREFIXES[prefix]
    raise ScpiError(-131, f"unknown unit in {text!r}")


def format_number(value: float) -> str:
    value = float(value)
    if math.isnan(value):
        return NOT_A_NUMBER
    if math.isinf(value):
        return "9.9E37" if value > 0 else "-9.9E37"
    return f"{value:.10g}".upper()


def quote(text: str) -> str:
    return '"' + text.replace('"', '""') + '"'


def block(data: bytes) -> bytes:
    """IEEE 488.2 definite-length block, always with nine digits for the length."""
    return b"#9%09d" % len(data) + data


@dataclass(frozen=True)
class Param:
    """One parameter of a command: a word or number, or the content of a string or block."""

    text: str
    quoted: bool = False


# --------------------------------------------------------------------------------------
# Kinds of parameters
# --------------------------------------------------------------------------------------


def short_form(word: str) -> str:
    """``CHANnel`` -> ``CHAN``: everything but the lower-case letters."""
    return re.sub(r"[a-z]", "", word).upper()


class Kind:
    """Converts a parameter to the value of a setting and back.  ``syntax`` is its documentation."""

    syntax = ""

    @property
    def answer(self) -> str:
        """Documentation of the text that :meth:`format` returns."""
        return self.syntax

    def parse(self, p: Param) -> Any:
        raise NotImplementedError

    def format(self, value: Any) -> str:
        return str(value)

    def check(self, value: Any) -> None:
        """Raise ScpiError if the setting must not have this value."""


class Number(Kind):
    """A number with limits.  ``words`` are names for special values, ``factor`` converts percent."""

    def __init__(
        self,
        unit: str = "",
        low: float = -math.inf,
        high: float = math.inf,
        *,
        words: Mapping[str, float] | None = None,
        factor: float = 1.0,
        name: str = "number",
    ) -> None:
        self.unit, self.low, self.high, self.factor = unit, low, high, factor
        self.words = Words(words) if words else None
        self.syntax = f"<{name}>" + "".join(f"|{word}" for word in words or ())
        self._name = name

    @property
    def answer(self) -> str:
        return f"<{self._name}>"

    @property
    def range_text(self) -> str:
        def show(value: float) -> str:
            if self.integer or self.unit in ("", "dB") or (self.unit == "s" and abs(value) >= 1):
                number = str(value) if self.integer else f"{value * self.factor:.10g}"
                return f"{number} {self.unit}".rstrip()
            return format_compact(value * self.factor, self.unit)

        if math.isinf(self.low) or math.isinf(self.high):
            return self.unit
        return f"{show(self.low)} to {show(self.high)}"

    integer = False

    def parse(self, p: Param) -> Any:
        if self.words is not None:
            with contextlib.suppress(ScpiError):
                return self.words.parse(p)
        value = parse_number(p.text, self.unit) / self.factor
        self.check(value)
        return value

    def check(self, value: Any) -> None:
        if self.words is not None and value in self.words.values:
            return
        if not self.low <= value <= self.high:
            raise ScpiError(-222, f"allowed: {self.range_text}")

    def format(self, value: Any) -> str:
        return format_number(value * self.factor)


class Integer(Number):
    integer = True

    def __init__(self, low: int, high: int, unit: str = "", words: Mapping[str, float] | None = None) -> None:
        super().__init__(unit, low, high, words=words, name="n")

    def parse(self, p: Param) -> int:
        text = p.text.strip()
        if text.isascii() and text.removeprefix("-").isdigit():  # exact, also beyond 2**53
            self.check(int(text))
            return int(text)
        value = super().parse(p)
        if value != int(value):
            raise ScpiError(-104, f"{p.text!r} is not a whole number")
        return int(value)

    def format(self, value: Any) -> str:
        return str(int(value))


class Switch(Kind):
    syntax = "ON|OFF"
    answer = "1|0"

    def parse(self, p: Param) -> bool:
        word = p.text.strip().upper()
        if word in ("ON", "TRUE"):
            return True
        if word in ("OFF", "FALSE"):
            return False
        try:
            return parse_number(word) != 0
        except ScpiError:
            raise ScpiError(-224, "use ON or OFF") from None

    def format(self, value: Any) -> str:
        return "1" if value else "0"


class Words(Kind):
    """Mnemonics with a short and a long form, e.g. ``{"RISing": Slope.RISING}``."""

    def __init__(self, words: Mapping[str, Any]) -> None:
        self.words = dict(words)
        self.values = tuple(self.words.values())
        self.syntax = "|".join(self.words)

    @property
    def answer(self) -> str:
        return "|".join(dict.fromkeys(self.format(value) for value in self.values))

    def parse(self, p: Param) -> Any:
        text = p.text.strip().upper()
        for word, value in self.words.items():
            if text in (word.upper(), short_form(word)):
                return value
        raise ScpiError(-224, f"{p.text!r}, use one of {', '.join(self.words)}")

    def check(self, value: Any) -> None:
        if value not in self.values:
            raise ScpiError(-224, f"{value!r}, use one of {', '.join(map(str, dict.fromkeys(self.values)))}")

    def format(self, value: Any) -> str:
        for word, known in self.words.items():
            if known == value:
                return short_form(word)
        return str(value).upper()


class Name(Kind):
    """One of a set of names in any case; they are written out in full, with or without quotes."""

    def __init__(self, names: Iterable[str], syntax: str = "") -> None:
        self.names = tuple(names)
        self.syntax = syntax or "|".join(self.names)

    def parse(self, p: Param) -> str:
        for name in self.names:
            if p.text.strip().lower() == name.lower():
                return name
        raise ScpiError(-224, f"{p.text!r}, use one of {', '.join(self.names)}")

    def check(self, value: Any) -> None:
        self.parse(Param(str(value)))


class Text(Kind):
    syntax = "<string>"

    def __init__(self, longest: int = 200) -> None:
        self.longest = longest

    def parse(self, p: Param) -> str:
        if len(p.text) > self.longest:
            raise ScpiError(-222, f"at most {self.longest} characters")
        return p.text

    def format(self, value: Any) -> str:
        return quote(str(value))


class Expression(Text):
    """What a math channel computes."""

    def parse(self, p: Param) -> str:
        text = super().parse(p)
        self.check(text)
        return text

    def check(self, value: Any) -> None:
        from scopestudio.dsp.math_channels import validate

        if problem := validate(value):
            raise ScpiError(-224, problem)


class Color(Kind):
    """``#RRGGBB`` as a string, or empty for the colour of the theme."""

    syntax = '"#RRGGBB"|""'

    def parse(self, p: Param) -> str:
        self.check(p.text)
        return p.text

    def check(self, value: Any) -> None:
        if value and not re.fullmatch(r"#[0-9A-Fa-f]{6}", str(value)):
            raise ScpiError(-224, 'write a colour as "#RRGGBB"')

    def format(self, value: Any) -> str:
        return quote(str(value))


class Source(Kind):
    """A trace.  ``CHANnel1`` is accepted for ``CH1`` because other makes call it that."""

    def __init__(self, names: Sequence[str] = SOURCES, *, empty: bool = False) -> None:
        """``empty`` allows an empty text for *none* or *automatic*."""
        self.names = names
        self._empty = empty
        kinds = dict.fromkeys(name.rstrip("0123456789") for name in names)
        self.syntax = "|".join(f"{kind}<n>" for kind in kinds)

    def parse(self, p: Param) -> str:
        name = re.sub(r"^(CHANNEL|CHAN)(?=\d)", "CH", p.text.strip().upper())
        name = re.sub(r"^REFERENCE(?=\d)", "REF", name)
        if name not in self.names and (name or not self._empty):
            raise ScpiError(-224, f"{p.text!r} is not a source, use one of {', '.join(self.names)}")
        return name

    def check(self, value: Any) -> None:
        self.parse(Param(str(value)))


# --------------------------------------------------------------------------------------
# Waiting until the instrument is done
# --------------------------------------------------------------------------------------


Result = TypeVar("Result")


class AcquisitionEnded(Exception):
    """An acquisition ended without the record that was waited for.  The text says why."""


class Completion:
    """Knows when an instrument has finished what one user told it to do.

    A single acquisition is complete when its record has been analysed.  After a stop, or after a change
    of settings while stopped, the frozen record is analysed once more, which has to be waited for too.
    """

    def __init__(self, instrument: Instrument) -> None:
        self._instrument = instrument
        self._changed = threading.Condition()
        self._armed = False  # this user has asked for a single acquisition
        self._before: int | None = None  # the acquisition before it, until its record has been fetched
        self._forced = False  # and has not wanted to wait for its trigger
        self._old: int | None = None  # number of the newest record from before run()
        self._problem: Exception | None = None  # what the instrument has reported since the start
        self._unsubscribe = [instrument.subscribe(name, self._notify) for name in ("result", "state")]
        self._unsubscribe.append(instrument.subscribe("error", self._note_problem))

    def close(self) -> None:
        for unsubscribe in self._unsubscribe:
            unsubscribe()

    def _notify(self, payload: Any) -> None:
        with self._changed:
            self._changed.notify_all()

    def _note_problem(self, error: Exception) -> None:
        self._problem = error
        self._notify(error)

    def _pause(self) -> None:
        with self._changed:
            self._changed.wait(0.02)

    # -- telling the instrument what to do ---------------------------------------------

    def run(self) -> None:
        if self._armed or not self._instrument.running:
            self.start(self._instrument.run)
        else:
            self._instrument.run()

    def start(self, action: Callable[[], Result]) -> Result:
        """Let ``action`` start a continuous run.  Records from before are not taken for its results."""
        self._before = None
        self._instrument.wait_idle(ANALYSIS_TIMEOUT)
        self._old = self._newest()
        return action()

    def single(self) -> None:
        self._instrument.engine.stop()  # so that all samples are taken from now on
        before = self._instrument.acquisition
        self._forced, self._problem = False, None
        self._instrument.single()
        self._armed, self._before = True, before

    def force(self) -> None:
        self._forced = True
        self._instrument.force_trigger()

    def stop(self) -> None:
        self._instrument.stop()

    def show(self, frame: T.Frame) -> None:
        """Show a frame from a file or from the history."""
        self._instrument.show_frame(frame)

    # -- waiting for it ----------------------------------------------------------------

    @property
    def busy(self) -> bool:
        instrument = self._instrument
        if not instrument.pending:
            self._armed = False
            return False
        return self._armed or not instrument.running  # what somebody else has armed is not awaited

    def wait(self, timeout: float | None = None, cancelled: Callable[[], bool] = lambda: False) -> bool:
        """Block until done.  False if ``timeout`` seconds have passed or ``cancelled()`` is true."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.busy:
            if cancelled() or (deadline is not None and time.monotonic() >= deadline):
                return False
            self._pause()
        return True

    def settle(self, cancelled: Callable[[], bool] = lambda: False) -> None:
        """Wait until the newest result belongs to the present settings, and to the present run.

        While running that takes one more record, which may not come without a trigger: the older one has
        to do then.
        """
        instrument, deadline = self._instrument, time.monotonic() + RECORD_TIMEOUT
        while instrument.running and time.monotonic() < deadline and not cancelled():
            last = instrument.last
            if (
                last is not None
                and not last.repeated  # an old record under the new settings, while a new one is on its way
                and last.frame.seq != self._old
                and _same_analysis(last.settings, instrument.settings)
            ):
                return
            self._pause()
        if not instrument.running:
            self.wait(ANALYSIS_TIMEOUT, cancelled)

    def capture(self, timeout: float, cancelled: Callable[[], bool] = lambda: False) -> AnalysisResult:
        """Acquire one fresh record, or a complete average, envelope or set of segments.

        In the trigger mode AUTO a record is taken without a trigger after the usual time if not a single
        trigger has come.  Raises TimeoutError, also when cancelled, and AcquisitionEnded if somebody else
        ends the acquisition.
        """
        self.single()
        try:
            automatic = self._instrument.settings.trigger.mode is T.TriggerMode.AUTO
            return self._fetch(timeout, cancelled, automatic)
        except TimeoutError:
            self.stop()
            raise

    def next(self, timeout: float, cancelled: Callable[[], bool] = lambda: False) -> AnalysisResult:
        """The next record: that of :meth:`single`, else the first one that is newer than the call.

        Raises TimeoutError, also when cancelled, and AcquisitionEnded.
        """
        if self._before is not None:
            return self._fetch(timeout, cancelled)
        instrument, deadline = self._instrument, time.monotonic() + timeout
        # A change of settings turns an old record into a new result, so records are compared.
        instrument.wait_idle(timeout)
        before = self._newest()
        while instrument.last is None or self._newest() == before:
            if cancelled() or time.monotonic() >= deadline:
                hint = "" if instrument.running else " The scope is stopped, start it with run()."
                raise TimeoutError(f"There was no new record within {timeout:g} s.{hint}")
            self._pause()
        return instrument.last

    def _newest(self) -> int | None:
        last = self._instrument.last
        return last.frame.seq if last is not None else None

    def _fetch(
        self, timeout: float, cancelled: Callable[[], bool], automatic: bool = False
    ) -> AnalysisResult:
        """The record of the acquisition that :meth:`single` has started, when it is complete.

        ``automatic``: take one without a trigger after the usual time if there is none.
        """
        instrument, before = self._instrument, self._before
        assert before is not None
        begin = quiet_since = time.monotonic()
        ended_at, triggers, asked = math.inf, -1, -math.inf
        plan = instrument.engine.plan
        patience = instrument.settings.trigger.auto_timeout_s + plan.duration + max(0.0, plan.delay_s)
        while True:
            now, pending = time.monotonic(), instrument.pending
            result = instrument.completed_since(before)
            # A forced trigger may be late and start another acquisition, which has to end as well.
            if result is not None and not (self._forced and pending):
                self._before = None
                done, wanted = _records(result)
                if done < wanted and not self._forced:
                    raise AcquisitionEnded(f"The acquisition was stopped after {done} of {wanted} records.")
                return result
            # The report of the end takes a moment.
            ended_at = math.inf if pending else min(ended_at, now)
            if now - ended_at > 0.05:
                self._before = None
                raise self._ended()
            if cancelled() or now - begin >= timeout:
                raise TimeoutError(self._too_late(timeout))
            if automatic and not self._forced:
                statistics = instrument.engine.statistics
                if statistics.triggers != triggers:  # its record may not be complete yet
                    triggers, quiet_since = statistics.triggers, now
                nothing = not statistics.averages and not statistics.segment
                if nothing and now - quiet_since >= patience + statistics.backlog_s and now - asked >= 0.05:
                    asked = now
                    instrument.engine.force_if_quiet()  # which knows whether a trigger has come meanwhile
            self._pause()

    def _ended(self) -> Exception:
        """Why the acquisition is over although there is no record."""
        instrument = self._instrument
        if instrument.state is T.RunState.ERROR and self._problem is not None:
            return self._problem
        if instrument.device is None:
            return AcquisitionEnded("The oscilloscope was disconnected before there was a record.")
        if instrument.running:
            return AcquisitionEnded(
                "The scope was switched to continuous running before there was a trigger."
            )
        return AcquisitionEnded("The acquisition was stopped before there was a trigger.")

    def _too_late(self, timeout: float) -> str:
        instrument = self._instrument
        if instrument.reconnecting:
            return f"The oscilloscope was unplugged and did not come back within {timeout:g} s."
        statistics, duration = instrument.engine.statistics, instrument.engine.plan.duration
        if done := statistics.segment or statistics.averages:
            return f"There were only {done} records within {timeout:g} s, not enough. Allow more time."
        if duration >= timeout:
            return f"One record takes {duration:.3g} s, more than the {timeout:g} s allowed. Allow more time."
        return f"There was no trigger within {timeout:g} s."


def _records(result: AnalysisResult) -> tuple[int, int]:
    """How many triggers an acquisition has recorded, and how many make it complete."""
    frame, wanted = result.frame, result.settings.acquisition
    if not frame.triggered:  # roll mode, or a forced record, which ends an acquisition at once
        return 1, 1
    if frame.segments > 1:
        return frame.segment + 1, frame.segments
    if wanted.mode in (T.AcqMode.AVERAGE, T.AcqMode.ETS):
        return frame.averages, wanted.average_count
    if wanted.mode is T.AcqMode.ENVELOPE and wanted.envelope_count:  # 0 = no limit
        return frame.averages, wanted.envelope_count
    return 1, 1


def _same_analysis(a: T.ScopeSettings, b: T.ScopeSettings) -> bool:
    """Do both settings lead to the same result?"""
    return a is b or _what_matters(a) == _what_matters(b)


def _what_matters(s: T.ScopeSettings) -> list[Any]:
    """The settings that a result depends on.  What only moves the view counts if it is measured."""
    timebase, gate = replace(s.timebase, view_offset_s=0.0), s.analysis.gate
    if gate != "zoom":
        timebase = replace(timebase, zoom_enabled=False, zoom_center=0.0, zoom_seconds_per_div=0.0)
    others = ("display", "timebase", *(() if gate == "cursors" else ("cursors",)))
    return [timebase, *(getattr(s, name) for name in s.__dataclass_fields__ if name not in others)]


# --------------------------------------------------------------------------------------
# Settings by path
# --------------------------------------------------------------------------------------


#: Parses a number as text for a unit: :func:`parse_number` or :func:`~scopestudio.core.units.parse_si`.
NumberParser = Callable[[str, str], float]


def setting_changes(
    instrument: Instrument, wanted: Mapping[str, Any], number: NumberParser = parse_si
) -> dict[str, Any]:
    """The changes for :meth:`Instrument.update_many` that lead to the ``wanted`` settings.

    ``wanted`` has paths and values.  The path may be that of a group of settings; its value is a mapping
    then, and what that leaves out stays as it is.  Lists of measurements and decoders, and the options,
    lines and thresholds of a protocol, are replaced as a whole.  A new protocol begins with its defaults.

    Raises KeyError for an unknown name and ValueError for a bad value, with a text for the user.
    """
    present = instrument.settings
    new = copy.deepcopy(present)
    for path in sorted(wanted, key=lambda path: not path.endswith(".protocol")):  # the others depend on it
        value = wanted[path]
        if path.endswith(".protocol"):
            path = path.removesuffix(".protocol")
            value = {"protocol": value}
        _put(new, path, _coerce(new, path, value, number))
    return dict(_differences(present, new))


def coerce_setting(instrument: Instrument, path: str, value: Any, number: NumberParser = parse_si) -> Any:
    """``value``, which may be text or JSON data, as the type that the setting ``path`` has.

    Checks the limits that the matching SCPI command has.  Raises KeyError for an unknown path and
    ValueError with a text for the user for a bad value.  ``number(text, unit)`` parses numbers.
    """
    return _coerce(instrument.settings, path, value, number)


def _find(settings: Any, path: str) -> Any:
    """The setting or group at ``path``.  Raises KeyError."""
    return functools.reduce(_step_into, path.split("."), settings) if path else settings


def _step_into(target: Any, part: str) -> Any:
    if isinstance(target, dict):
        return target[part]
    if isinstance(target, list) and part.isdecimal() and int(part) < len(target):
        return target[int(part)]
    if part in getattr(target, "__dataclass_fields__", ()):
        return getattr(target, part)
    raise KeyError(part)


def _put(settings: T.ScopeSettings, path: str, value: Any) -> None:
    parent, _, name = path.rpartition(".")
    owner = _find(settings, parent)
    if isinstance(owner, dict):
        owner[name] = value
    elif isinstance(owner, list):
        owner[int(name)] = value
    else:
        setattr(owner, name, value)


def _differences(old: Any, new: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Path and new value of every setting in which two groups differ."""
    if is_dataclass(old):
        for name in old.__dataclass_fields__:
            yield from _differences(
                getattr(old, name), getattr(new, name), f"{path}.{name}" if path else name
            )
    elif path in _FIXED_LISTS:
        for index, (one, other) in enumerate(zip(old, new, strict=True)):
            yield from _differences(one, other, f"{path}.{index}")
    elif old != new:
        yield path, new


#: These always have the same number of entries, so every entry has a path.
_FIXED_LISTS = ("math", "references")
_FREE_LISTS = {"measurements": T.MeasurementRequest, "decoders": T.DecoderSettings}


def _coerce(settings: T.ScopeSettings, path: str, value: Any, number: NumberParser) -> Any:
    parent, _, name = path.rpartition(".")
    owner = None
    try:
        owner = _find(settings, parent)
        old = None if isinstance(owner, dict) else _step_into(owner, name)
    except KeyError:
        raise KeyError(f"There is no setting {path!r}.") from None
    if isinstance(owner, dict):
        protocol = _find(settings, parent.rpartition(".")[0]).protocol
        return _entry(protocol, parent, name, value, number)
    if isinstance(value, str) and (is_dataclass(old) or isinstance(old, (list, dict))):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError) as error:
            raise ValueError(f"{path} needs JSON: {error}.") from None
    return _checked(owner, path, old, value, number)


def _checked(owner: Any, path: str, old: Any, value: Any, number: NumberParser) -> Any:
    """``value`` for the setting ``path`` of the group ``owner``, which is ``old`` now."""
    if is_dataclass(old):
        return _checked_group(path, old, value, number)
    if isinstance(old, list):
        return _checked_list(path, old, value, number)
    if isinstance(old, dict):
        entries = _object(path, value)
        return {str(k): _entry(owner.protocol, path, str(k), v, number) for k, v in entries.items()}
    kind = _kind_of(path)
    if path == "trigger.serial.event":
        kind = Name(DECODERS[owner.protocol].trigger_events) if owner.protocol in DECODERS else None
    return _single(old, kind, path, value, number)


def _object(path: str, value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be an object with names and values.")
    return value


def _checked_group(path: str, old: Any, value: Any, number: NumberParser) -> Any:
    """A copy of the group ``old`` with the settings that ``value`` names."""
    value = _object(path, value)
    for name in value:
        if name not in old.__dataclass_fields__:
            raise KeyError(f"There is no setting '{path}.{name}'.")
    if "protocol" in value:
        protocol = _checked(old, f"{path}.protocol", old.protocol, value["protocol"], number)
        old = old if protocol == old.protocol else _fresh(old, protocol)
    changes = {
        name: _checked(old, f"{path}.{name}", getattr(old, name), entry, number)
        for name, entry in value.items()
    }
    return replace(old, **changes)


def _fresh(old: Any, protocol: str) -> Any:
    """Options, lines and events belong to a protocol, so another one starts with its defaults."""
    if isinstance(old, T.SerialTriggerSettings):
        events = DECODERS[protocol].trigger_events
        return T.SerialTriggerSettings(protocol=protocol, event=next(iter(events), "data"))
    return T.DecoderSettings(protocol=protocol, enabled=old.enabled)


def _checked_list(path: str, old: list, value: Any, number: NumberParser) -> list:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{path} must be a list.")
    if path in _FIXED_LISTS:
        if len(value) > len(old):
            raise ValueError(f"{path} has only {len(old)} entries.")
        new = [_checked(None, f"{path}.{k}", old[k], entry, number) for k, entry in enumerate(value)]
        return new + old[len(new) :]
    if path == "decoders" and len(value) > MAX_DECODERS:
        raise ValueError(f"There can be {MAX_DECODERS} decoders at most.")
    if path in _FREE_LISTS:
        item = _FREE_LISTS[path]
        return [_checked(None, f"{path}.{k}", item(), entry, number) for k, entry in enumerate(value)]
    kind = _kinds()[f"{path}.*"]
    return list(dict.fromkeys(_single("", kind, f"{path}.{k}", v, number) for k, v in enumerate(value)))


def _entry(protocol: str, path: str, key: str, value: Any, number: NumberParser) -> Any:
    """Value of ``key`` in the options, lines (``sources``) or thresholds of a protocol."""
    table, general = path.rpartition(".")[2], _general(path)
    if table == "options":
        try:
            return decoder_options(protocol, {key: value}, number)[key]
        except (ValueError, ScpiError) as error:
            raise ValueError(f"{path}: {error}") from None
    if table == "sources":
        known = [line.key for line in DECODERS[protocol].lines] if protocol in DECODERS else []
        if key not in known:
            raise KeyError(f"There is no setting '{path}.{key}'. Lines of {protocol}: {', '.join(known)}.")
        return _single("", _kinds()[f"{general}.*"], f"{path}.{key}", value, number)
    if key not in SOURCES:
        raise KeyError(f"There is no setting '{path}.{key}'. The names are {', '.join(SOURCES)}.")
    return _single(0.0, _kinds()[f"{general}.*"], f"{path}.{key}", value, number)


def _single(old: Any, kind: Kind | None, path: str, value: Any, number: NumberParser) -> Any:
    """``value`` as a text, number, switch or choice, like ``old``, within the limits of ``kind``."""
    try:
        new = _convert(old, kind, path, value, number)
        if kind is not None:
            kind.check(new)
    except ScpiError as error:
        raise ValueError(f"{path}: {str(error).partition(';')[2] or error}") from None
    return new


def _convert(old: Any, kind: Kind | None, path: str, value: Any, number: NumberParser) -> Any:
    if isinstance(old, str) and not isinstance(old, enum.Enum):
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise ValueError(f"{path} must be a text.")
        return _word(kind, path, str(value))
    if isinstance(value, str):
        return _from_text(old, kind, path, value, number)
    if isinstance(old, enum.Enum):
        try:
            return type(old)(value)
        except ValueError:
            raise ValueError(f"{path} must be one of {', '.join(type(old))}.") from None
    if isinstance(old, bool):
        if value not in (True, False):
            raise ValueError(f"{path} must be on or off.")
        return bool(value)
    if isinstance(old, int) and isinstance(value, int) and not isinstance(value, bool):
        return value  # exact, also beyond 2**53
    try:
        result = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        result = math.nan
    if not math.isfinite(result) or (isinstance(old, int) and result != int(result)):
        raise ValueError(f"{path} must be a {'whole ' if isinstance(old, int) else ''}number.")
    return int(result) if isinstance(old, int) else result


def _word(kind: Kind | None, path: str, text: str) -> str:
    """A text setting; if it has a fixed set of values, their names in SCPI are accepted too."""
    if not isinstance(kind, (Words, Name)):
        return kind.parse(Param(text)) if isinstance(kind, Source) else text
    known = kind.values if isinstance(kind, Words) else kind.names
    if text in known:
        return text
    try:
        return kind.parse(Param(text))
    except ScpiError:
        raise ValueError(f"{path} must be one of {', '.join(map(str, dict.fromkeys(known)))}.") from None


def _from_text(old: Any, kind: Kind | None, path: str, text: str, number: NumberParser) -> Any:
    if isinstance(old, enum.Enum):
        with contextlib.suppress(ScpiError):
            if isinstance(kind, Words):
                return kind.parse(Param(text))
        for member in type(old):
            if text.strip().lower() in (member.value.lower(), member.name.lower()):
                return member
        raise ValueError(f"{path} must be one of {', '.join(type(old))}.")
    if isinstance(old, bool):
        return Switch().parse(Param(text))
    if isinstance(kind, Number) and kind.words is not None:
        with contextlib.suppress(ScpiError):
            return kind.words.parse(Param(text))
    if isinstance(old, int) and text.strip().isdecimal():
        return int(text)
    try:
        value = _tidy(number(text, kind.unit if isinstance(kind, Number) else ""))
    except ValueError:
        raise ValueError(f"{path}: {text!r} is not a number.") from None
    return _convert(old, kind, path, value, number)


def option_value(option: Option, text: Any, number: NumberParser = parse_si) -> Any:
    """``text`` as a value for a decoder option.  Raises ValueError with a text for the user."""
    if option.choices:
        for choice in option.choices:
            if str(choice).lower() == str(text).strip().lower():
                return choice
        raise ValueError(f"{option.key} must be one of {', '.join(map(str, option.choices))}.")
    if isinstance(option.default, bool):
        try:
            return Switch().parse(Param(str(text)))
        except ScpiError:
            raise ValueError(f"{option.key} must be on or off.") from None
    if not isinstance(text, (str, int, float)):
        raise ValueError(f"{option.key} must be a number or a text.")
    if not isinstance(option.default, (int, float)):
        return str(text)
    try:
        value = number(text, option.unit) if isinstance(text, str) else float(text)
    except ValueError:
        raise ValueError(f"{option.key}: {text!r} is not a number.") from None
    low = -math.inf if option.minimum is None else option.minimum
    high = math.inf if option.maximum is None else option.maximum
    if not low <= value <= high:
        raise ValueError(f"{option.key} must be between {low:g} and {high:g}.")
    return int(value) if isinstance(option.default, int) else value


def decoder_options(
    protocol: str, options: Mapping[str, Any], number: NumberParser = parse_si
) -> dict[str, Any]:
    """Checked options for ``protocol``.  Raises ValueError for unknown names and bad values."""
    if protocol not in DECODERS:
        raise ValueError(f"There is no protocol {protocol!r}. Known: {', '.join(sorted(DECODERS))}.")
    known = {option.key: option for option in DECODERS[protocol].options}
    unknown = [key for key in options if key not in known]
    if unknown:
        raise ValueError(f"{protocol} has no option {unknown[0]!r}. Known: {', '.join(known)}.")
    return {key: option_value(known[key], value, number) for key, value in options.items()}


def annotation_dict(a: Annotation) -> dict[str, Any]:
    """Decoded data for JSON output."""
    return {
        "start": a.t_start,
        "stop": a.t_stop,
        "row": a.row,
        "kind": a.kind,
        "text": a.text,
        "value": a.value,
        "error": a.error,
        "detail": a.detail,
    }


def screen_range(instrument: Instrument) -> tuple[float, float]:
    """First and last time on the screen, which shows the newest record."""
    present = instrument.settings
    settings = instrument.last.settings if instrument.last is not None else present
    span = settings.timebase.seconds_per_div * T.H_DIVS
    # Moving the screen does not make a new result.
    start = present.timebase.view_offset_s - span * settings.trigger.position
    return start, start + span


def screen_part(trace: T.Trace, instrument: Instrument) -> T.Trace:
    """What the screen shows of a trace; all of it if that is nothing, e.g. for a waveform from a file.

    A stopped record holds everything that was in the memory, so its length depends on chance.
    """
    part = trace.slice(*screen_range(instrument))
    return part if len(part.y) else trace


def spectrum_of(result: AnalysisResult, key: str) -> Spectrum:
    """Spectrum of a trace from the result, or computed now if the FFT is switched off."""
    if key in result.spectra:
        return result.spectra[key]
    trace = result.frame.traces.get(key)
    if trace is None or len(trace.y) < 16:
        raise ValueError(f"There is no waveform of {key}. Switch it on and capture again.")
    settings = result.settings.spectrum
    return compute_spectrum(trace, settings, remove_mean=settings.remove_dc)


# --------------------------------------------------------------------------------------
# Command table: building blocks
# --------------------------------------------------------------------------------------

Handler = Callable[["ScpiSession", int, list[Param]], Any]


@dataclass(frozen=True)
class Command:
    """One line of the command table."""

    header: str  # [optional nodes], {alternatives|...} and <n> for a numeric suffix
    help: str
    write: Handler | None = None
    read: Handler | None = None
    parameters: str = ""  # of the command, for the documentation
    query: str = ""  # parameters of the query
    returns: str = ""
    needs: tuple[int, int] = (0, 0)  # fewest and most parameters of the command
    query_needs: tuple[int, int] = (0, 0)
    suffixes: int = 0  # largest <n>, 0 = the header has no <n>
    path: str = ""  # setting behind it, with {n} or {i} for the numeric suffix
    kind: Kind | None = None


@dataclass(frozen=True)
class Group:
    title: str
    intro: str
    commands: tuple[Command, ...]


_LIMITS = Words({"MINimum": "low", "MAXimum": "high", "DEFault": "default"})


def _limit(command: Command, n: int, p: Param) -> Any:
    """Value of MIN, MAX or DEF for a setting; raises ScpiError if ``p`` is none of them."""
    which = _LIMITS.parse(p)
    if which == "default":
        return _find(T.ScopeSettings(), _path(command.path, n))
    return getattr(command.kind, which)


def _path(template: str, n: int) -> str:
    return template.format(n=n, i=n - 1)


def setting(header: str, path: str, kind: Kind, text: str, suffixes: int = 0) -> Command:
    """Command and query of one setting."""

    def write(s: ScpiSession, n: int, p: list[Param]) -> None:
        if isinstance(kind, Number):
            with contextlib.suppress(ScpiError):
                s.update({_path(path, n): _limit(command, n, p[0])})
                return
        s.update({_path(path, n): kind.parse(p[0])})

    def read(s: ScpiSession, n: int, p: list[Param]) -> str:
        value = _limit(command, n, p[0]) if p else s.instrument.get(_path(path, n))
        return kind.format(value)

    numeric = isinstance(kind, Number)
    command = Command(
        header,
        text,
        write,
        read,
        kind.syntax,
        "[MIN|MAX|DEF]" if numeric else "",
        kind.answer,
        (1, 1),
        (0, int(numeric)),
        suffixes,
        path,
        kind,
    )
    return command


def action(header: str, function: Callable[[ScpiSession], Any], text: str) -> Command:
    return Command(header, text, write=lambda s, n, p: function(s))


def query(
    header: str,
    function: Handler,
    text: str,
    returns: str,
    parameters: str = "",
    needs: tuple[int, int] = (0, 0),
    suffixes: int = 0,
) -> Command:
    return Command(
        header, text, read=function, query=parameters, returns=returns, query_needs=needs, suffixes=suffixes
    )


# --------------------------------------------------------------------------------------
# Command table: handlers that are more than one setting
# --------------------------------------------------------------------------------------


def _channel_scale(s: ScpiSession, n: int, p: list[Param]) -> None:
    """Units per division at the probe tip; the setting is volts per division at the input."""
    channel = s.instrument.settings.channel(f"CH{n}")
    factor = channel.probe * abs(channel.unit_per_volt) or 1.0
    low, high = T.VOLTS_PER_DIV[0], T.VOLTS_PER_DIV[-1]
    value = _limited(p[0], low * factor, high * factor, factor, "V") / factor
    if not low * 0.999999 <= value <= high * 1.000001:
        raise ScpiError(-222, f"allowed: {low * factor:g} to {high * factor:g} {channel.unit} per division")
    s.update({f"ch{n}.volts_per_div": min(max(value, low), high)})


def _limited(p: Param, low: float, high: float, default: float, unit: str) -> float:
    with contextlib.suppress(ScpiError):
        return {"low": low, "high": high, "default": default}[_LIMITS.parse(p)]
    return parse_number(p.text, unit)


def _channel_scale_query(s: ScpiSession, n: int, p: list[Param]) -> float:
    channel = s.instrument.settings.channel(f"CH{n}")
    factor = channel.probe * abs(channel.unit_per_volt) or 1.0
    if p:
        return _limited(p[0], T.VOLTS_PER_DIV[0] * factor, T.VOLTS_PER_DIV[-1] * factor, factor, "V")
    return channel.units_per_div


def _channel_offset(s: ScpiSession, n: int, p: list[Param]) -> None:
    channel = s.instrument.settings.channel(f"CH{n}")
    divisions = parse_number(p[0].text, "V") / (channel.units_per_div or 1.0)
    _POSITION.check(divisions)
    s.update({f"ch{n}.position_div": divisions})


def _channel_offset_query(s: ScpiSession, n: int, p: list[Param]) -> float:
    channel = s.instrument.settings.channel(f"CH{n}")
    return channel.position_div * channel.units_per_div


def _bandwidth(s: ScpiSession, n: int, p: list[Param]) -> None:
    if p[0].text.strip().upper() in ("OFF", "0"):
        s.update({f"ch{n}.filter.kind": T.FilterKind.NONE})
        return
    corner = _FILTER_CORNER.parse(p[0])
    s.update({f"ch{n}.filter.kind": T.FilterKind.LOWPASS, f"ch{n}.filter.high_hz": corner})


def _bandwidth_query(s: ScpiSession, n: int, p: list[Param]) -> float:
    f = s.instrument.settings.channel(f"CH{n}").filter
    return f.high_hz if f.kind is T.FilterKind.LOWPASS else 0.0


def _half_level(s: ScpiSession) -> None:
    source = s.instrument.settings.trigger.source
    level = level_50_percent(s.trace(source).y)
    if math.isnan(level):
        raise ScpiError(-230, f"{source} has no samples")
    s.update({"trigger.level": level})


_STATUS_WORDS = {
    T.RunState.DISCONNECTED: "NODEV",
    T.RunState.STOPPED: "STOP",
    T.RunState.ARMED: "WAIT",
    T.RunState.TRIGGERED: "TD",
    T.RunState.AUTO: "AUTO",
    T.RunState.ROLL: "ROLL",
    T.RunState.ERROR: "ERROR",
}


def _serial_protocol(s: ScpiSession, n: int, p: list[Param]) -> None:
    _change(s, {"trigger.serial.protocol": _PROTOCOL.parse(p[0])})


def _serial_event(s: ScpiSession, n: int, p: list[Param]) -> None:
    events = DECODERS[s.instrument.settings.trigger.serial.protocol].trigger_events
    s.update({"trigger.serial.event": Name(events).parse(p[0])})


def _entry_commands(
    header: str, path: str, protocol: Callable[[ScpiSession, int], str], suffixes: int
) -> list:
    """``:OPTion``, ``:LINE`` and ``:THReshold`` of a decoder or of the serial trigger."""

    def option(s: ScpiSession, n: int, p: list[Param]) -> None:
        name, key = protocol(s, n), p[0].text.strip().lower()
        value = decoder_options(name, {key: p[1].text}, parse_number)
        s.update({f"{_path(path, n)}.options": s.instrument.get(f"{_path(path, n)}.options") | value})

    def option_query(s: ScpiSession, n: int, p: list[Param]) -> str:
        known = {o.key: o.default for o in DECODERS[protocol(s, n)].options}
        key = Name(known).parse(p[0])
        value = s.instrument.get(f"{_path(path, n)}.options").get(key, known[key])
        if isinstance(value, bool):
            return Switch().format(value)
        return format_number(value) if isinstance(value, float) else str(value)

    def line(s: ScpiSession, n: int, p: list[Param]) -> None:
        key = Name(entry.key for entry in DECODERS[protocol(s, n)].lines).parse(p[0])
        sources = dict(s.instrument.get(f"{_path(path, n)}.sources"))
        if p[1].text.strip().upper() in ("NONE", ""):
            sources.pop(key, None)
        else:
            sources[key] = Source().parse(p[1])
        s.update({f"{_path(path, n)}.sources": sources})

    def line_query(s: ScpiSession, n: int, p: list[Param]) -> str:
        key = Name(entry.key for entry in DECODERS[protocol(s, n)].lines).parse(p[0])
        return s.instrument.get(f"{_path(path, n)}.sources").get(key, "") or "AUTO"

    def threshold(s: ScpiSession, n: int, p: list[Param]) -> None:
        source, levels = Source().parse(p[0]), dict(s.instrument.get(f"{_path(path, n)}.thresholds"))
        if p[1].text.strip().upper() == "AUTO":
            levels.pop(source, None)
        else:
            levels[source] = parse_number(p[1].text, "V")
        s.update({f"{_path(path, n)}.thresholds": levels})

    def threshold_query(s: ScpiSession, n: int, p: list[Param]) -> Any:
        levels = s.instrument.get(f"{_path(path, n)}.thresholds")
        return levels.get(Source().parse(p[0]), "AUTO")

    def entry(
        name: str, write: Handler, read: Handler, first: str, second: str, text: str, key: str
    ) -> Command:
        return Command(
            f"{header}:{name}", text, write, read, f"{first},{second}", first, second, (2, 2), (1, 1), suffixes,
            f"{path}.{key}",
        )  # fmt: skip

    return [
        entry("OPTion", option, option_query, "<option>", "<value>", "Option of the decoder, see the list of protocols.", "options"),
        entry("LINE", line, line_query, "<line>", "CH<n>|MATH<n>|REF<n>|NONE", "Trace that carries a line. Without any assignment the lines are taken in order. The query says AUTO then.", "sources"),
        entry("THReshold", threshold, threshold_query, "CH<n>|MATH<n>|REF<n>", "<level>|AUTO", "Logic level of a trace.", "thresholds"),
    ]  # fmt: skip


def _decoder_protocol(s: ScpiSession, n: int) -> str:
    return s.decoder(n).protocol


def _set_decoder(s: ScpiSession, n: int, p: list[Param]) -> None:
    protocol = _PROTOCOL.parse(p[0])
    with s.lock:
        decoders = copy.deepcopy(s.instrument.settings.decoders)
        if n > len(decoders) + 1:
            raise ScpiError(-114, f"the next free decoder is {len(decoders) + 1}")
        if n <= len(decoders) and decoders[n - 1].protocol == protocol:
            return
        decoders[n - 1 : n] = [T.DecoderSettings(protocol=protocol)]
        s.update({"decoders": decoders})


def _delete_decoder(s: ScpiSession, n: int, p: list[Param]) -> None:
    with s.lock:
        s.decoder(n)
        decoders = copy.deepcopy(s.instrument.settings.decoders)
        del decoders[n - 1]
        s.update({"decoders": decoders})


def _decoded(s: ScpiSession, n: int) -> list[Annotation]:
    s.decoder(n)
    result = s.result()
    problem = result.errors.get(f"decoder{n - 1}")
    if problem:
        raise ScpiError(-221, problem)
    return result.annotations[n - 1] if n <= len(result.annotations) else []


def _decode_data(s: ScpiSession, n: int, p: list[Param]) -> bytes:
    rows = {a.strip().lower() for a in (p[0].text.split("|") if p else ())}
    found = [a for a in _decoded(s, n) if not rows or a.row.partition("/")[0] in rows]
    return dump_json([annotation_dict(a) for a in found]).encode()


def _measure_arguments(p: list[Param]) -> T.MeasurementRequest:
    """``<kind>[,<source>[,<source2>]]``"""
    kind = _KIND.parse(p[0])
    source = Source().parse(p[1]) if len(p) > 1 else "CH1"
    return T.MeasurementRequest(kind, source, Source().parse(p[2]) if len(p) > 2 else "")


def _measure(s: ScpiSession, n: int, p: list[Param]) -> float:
    request = _measure_arguments(p)
    s.result()
    return s.instrument.measure(request.kind, request.source, request.source2)


def _add_item(s: ScpiSession, n: int, p: list[Param]) -> None:
    request = _measure_arguments(p)
    with s.lock:
        requests = list(s.instrument.settings.measurements)
        if request not in requests:
            s.update({"measurements": [*requests, request]})


def _find_item(s: ScpiSession, p: list[Param]) -> Any:
    wanted = _measure_arguments(p)
    for item in s.result().measurements:
        if item.request == wanted:
            return item
    if wanted in s.instrument.settings.measurements:
        raise ScpiError(-230, "no record has been measured since the item was added")
    raise ScpiError(-221, "add the measurement with MEASure:ITEM first")


def _clear_items(s: ScpiSession, n: int, p: list[Param]) -> None:
    with s.lock:
        requests = list(s.instrument.settings.measurements)
        if p:
            number = Integer(1, max(len(requests), 1)).parse(p[0])
            if not requests:
                raise ScpiError(-221, "there are no measurements")
            del requests[number - 1]
        else:
            requests = []
        s.update({"measurements": requests})


def _list_items(s: ScpiSession, n: int, p: list[Param]) -> bytes:
    return dump_json(
        [
            {"kind": r.kind, "source": r.source, "source2": r.source2}
            for r in s.instrument.settings.measurements
        ]
    ).encode()


_STATISTICS = Words(
    {
        "CURRent": "last",
        "MEAN": "mean",
        "MINimum": "min",
        "MAXimum": "max",
        "STDev": "std",
        "COUNt": "count",
    }
)


def _item_statistic(s: ScpiSession, n: int, p: list[Param]) -> float:
    return getattr(_find_item(s, p[1:]).stats, _STATISTICS.parse(p[0]))


def _thresholds(s: ScpiSession, n: int, p: list[Param]) -> None:
    low, middle, high = (parse_number(x.text, "%") / 100 for x in p)
    if not 0 < low < middle < high < 1:
        raise ScpiError(-222, "0 < low < middle < high < 100 percent")
    names = ("low", "mid", "high")
    s.update({f"analysis.threshold_{k}": v for k, v in zip(names, (low, middle, high), strict=True)})


def _thresholds_query(s: ScpiSession, n: int, p: list[Param]) -> str:
    a = s.instrument.settings.analysis
    return ",".join(format_number(100 * v) for v in (a.threshold_low, a.threshold_mid, a.threshold_high))


def _spectrum_sources(s: ScpiSession, n: int, p: list[Param]) -> None:
    s.update({"spectrum.sources": list(dict.fromkeys(Source().parse(x) for x in p))})


def _first_spectrum_source(s: ScpiSession, p: list[Param]) -> str:
    if p:
        return Source().parse(p[0])
    sources = s.instrument.settings.spectrum.sources
    return sources[0] if sources else "CH1"


def _spectrum(s: ScpiSession, p: list[Param]) -> Spectrum:
    return spectrum_of(s.result(), _first_spectrum_source(s, p))


def _spectrum_peaks(s: ScpiSession, n: int, p: list[Param]) -> str:
    settings = s.instrument.settings.spectrum
    peaks = find_peaks(
        _spectrum(s, p),
        settings.peak_count,
        settings.peak_threshold_db,
        f_min=settings.start_hz,
        f_max=settings.stop_hz,
    )
    return ",".join(f"{format_number(k.frequency)},{format_number(k.level)}" for k in peaks) or NOT_A_NUMBER


def _spectrum_quality(name: str) -> Handler:
    def read(s: ScpiSession, n: int, p: list[Param]) -> Any:
        found = trace_quality(s.trace(_first_spectrum_source(s, p)))
        return dump_json(found).encode() if not name else getattr(found, name)

    return read


def _spectrum_data(s: ScpiSession, n: int, p: list[Param]) -> bytes:
    return s.encode_values(_spectrum(s, p).values())


def _mask_data(s: ScpiSession, n: int, p: list[Param]) -> None:
    mask = Mask.from_json(p[0].text)
    s.instrument.set_mask(mask)


def _mask_data_query(s: ScpiSession, n: int, p: list[Param]) -> bytes:
    if s.instrument.mask is None:
        raise ScpiError(-221, "there is no mask, make one with MASK:CREate")
    return s.instrument.mask.to_json().encode()


def _create_mask(s: ScpiSession) -> None:
    s.result()
    s.instrument.mask_from_current()


def _mask_result(s: ScpiSession, n: int, p: list[Param]) -> str:
    outcome = s.result().mask
    return "NONE" if outcome is None or not outcome.valid else "PASS" if outcome.passed else "FAIL"


def _save_reference(s: ScpiSession, n: int, p: list[Param]) -> None:
    trace = s.trace(Source().parse(p[0]))
    s.instrument.store_reference(f"REF{n}", trace)


def _clear_reference(s: ScpiSession, n: int, p: list[Param]) -> None:
    if f"REF{n}" in s.instrument.references:
        s.instrument.clear_reference(f"REF{n}")


def _power(s: ScpiSession, n: int, p: list[Param]) -> bytes:
    settings = s.instrument.settings.power
    result = analyze_power(
        s.trace(settings.voltage),
        s.trace(settings.current),
        frequency=settings.frequency_hz or None,
        iec_class=settings.iec_class,
        rated_power=settings.rated_power_w,
    )
    return dump_json(result).encode()


def _jitter(s: ScpiSession, n: int, p: list[Param]) -> bytes:
    settings = s.instrument.settings.jitter
    trace = s.trace(settings.source)
    if settings.kind == "eye":
        eye = jitter_analysis.eye_diagram(trace, settings.unit_interval_s or None)
        return dump_json({k: v for k, v in vars(eye).items() if k != "density"}).encode()
    functions = {
        "period": jitter_analysis.period_jitter,
        "cycle": jitter_analysis.cycle_to_cycle,
        "half": jitter_analysis.half_period,
    }
    if settings.kind == "tie":
        found = jitter_analysis.tie(trace, settings.unit_interval_s or None)
    else:
        found = functions[settings.kind](trace)
    names = ("kind", "count", "mean", "rms", "minimum", "maximum", "pk_pk", "period", "frequency")
    return dump_json({name: getattr(found, name) for name in names}).encode()


def _bode_point(s: ScpiSession, n: int, p: list[Param]) -> str:
    settings = s.instrument.settings.bode
    frequency = _POSITIVE_FREQUENCY.parse(p[0])
    found = measure_point(s.trace(settings.reference), s.trace(settings.output), frequency)
    return ",".join(map(format_number, (found.frequency, found.magnitude_db, found.phase_deg)))


def _demo_signal(s: ScpiSession, n: int, p: list[Param]) -> None:
    key = Name(SIGNALS, "<signal>").parse(p[0])
    s.demo.set_signal(f"CH{n}", key, **_signal_parameters(SIGNALS[key], p[1:]))


def _demo_pair(s: ScpiSession, n: int, p: list[Param]) -> None:
    key = Name(PAIRS, "<signal pair>").parse(p[0])
    s.demo.set_pair(key, **_signal_parameters(PAIRS[key], p[1:]))


def _signal_parameters(definition: Any, params: list[Param]) -> dict[str, Any]:
    """``frequency=2kHz`` ... as arguments for the signal generator."""
    known = {param.key: param for param in definition.params}
    values: dict[str, Any] = {}
    for p in params:
        name, equals, text = p.text.partition("=")
        name = name.strip().lower()
        if not equals or name not in known:
            raise ScpiError(-224, f"write name=value with one of {', '.join(known)}")
        default = known[name].default
        if isinstance(default, bool):
            values[name] = Switch().parse(Param(text))
        elif isinstance(default, (int, float)):
            values[name] = parse_number(text, known[name].unit)
        else:
            values[name] = text.strip()
    return values


def _demo_signal_query(s: ScpiSession, n: int, p: list[Param]) -> bytes:
    info = s.demo.signal(f"CH{n}")
    return dump_json({"signal": info.key, "parameters": info.params, "pair": info.pair}).encode()


def _demo_catalog(s: ScpiSession, n: int, p: list[Param]) -> bytes:
    def describe(definitions: Mapping[str, Any]) -> dict[str, Any]:
        return {key: d.defaults for key, d in definitions.items()}

    return dump_json({"signals": describe(SIGNALS), "pairs": describe(PAIRS)}).encode()


def _scenarios() -> Mapping[str, Any]:
    from scopestudio.device.demo import SCENARIOS

    return SCENARIOS


def _load_scenario(s: ScpiSession, n: int, p: list[Param]) -> None:
    name = Name(_scenarios(), "<name>").parse(p[0])
    if not hasattr(s.instrument.device, "load_scenario"):
        raise ScpiError(-241, "demo signals need the demo device")
    s.completion.start(lambda: s.instrument.load_scenario(name))


def _connect(s: ScpiSession, n: int, p: list[Param]) -> None:
    from scopestudio.device.discovery import find_devices, open_device

    wanted = p[0].text.strip()
    devices = find_devices(include_demo=True)
    if wanted.upper() == "DEMO":
        found = devices[-1]
    elif wanted.upper() == "AUTO":
        found = devices[0]
    else:
        found = next((d for d in devices if d.serial and d.serial.lower() == wanted.lower()), None)
        if found is None:
            raise ScpiError(-241, f"no oscilloscope with the serial number {wanted}")
    s.instrument.connect(open_device(found))


def _device_info(s: ScpiSession, n: int, p: list[Param]) -> bytes:
    info = s.instrument.device_info
    if info is None:
        return b"null"
    calibration = s.instrument.engine.calibration.source
    return dump_json({**json_ready(info), "calibration": calibration}).encode()


def _device_catalog(s: ScpiSession, n: int, p: list[Param]) -> bytes:
    from scopestudio.device.discovery import find_devices

    found = find_devices(include_demo=True)
    return dump_json(
        [{"model": d.model, "serial": d.serial, "location": d.location, "state": d.state} for d in found]
    ).encode()


def _show_history(s: ScpiSession, n: int, p: list[Param]) -> None:
    frames = s.instrument.engine.history.snapshot()
    if not frames:
        raise ScpiError(-230, "the history is empty")
    s.completion.show(frames[-Integer(1, len(frames)).parse(p[0])])


def _all_settings(s: ScpiSession, n: int, p: list[Param]) -> None:
    try:
        data = json.loads(p[0].text)
    except (ValueError, RecursionError) as error:
        raise ScpiError(-224, f"no valid JSON: {error}") from None
    if not isinstance(data, dict):
        raise ScpiError(-224, "the settings must be a JSON object")
    _change(s, data)


def _change(s: ScpiSession, wanted: Mapping[str, Any]) -> None:
    with s.lock:
        s.update(setting_changes(s.instrument, wanted, parse_number))


def _set_any(s: ScpiSession, n: int, p: list[Param]) -> None:
    _change(s, {p[0].text.strip(): p[1].text})


def _get_any(s: ScpiSession, n: int, p: list[Param]) -> Any:
    if not p:
        return dump_json(T.to_dict(s.instrument.settings)).encode()
    value = T.to_dict(s.instrument.get(p[0].text.strip()))
    if isinstance(value, (dict, list)):
        return dump_json(value).encode()
    return quote(value) if isinstance(value, str) else value


def _reset(s: ScpiSession) -> None:
    """Factory settings and stop.  Display and device settings are the user's and stay."""
    s.completion.stop()
    old = s.instrument.settings
    s.instrument.apply_settings(replace(T.ScopeSettings(), display=old.display, device=old.device))
    s.reset_waveform()


def _autoset(s: ScpiSession) -> None:
    if not s.completion.start(s.instrument.autoset):
        raise ScpiError(-200, "no signal was found")


def _save_preset(s: ScpiSession, n: int, p: list[Param]) -> None:
    PresetStore().save(Text(100).parse(p[0]), s.instrument.settings, overwrite=True)


def _load_preset(s: ScpiSession, n: int, p: list[Param]) -> None:
    try:
        preset = PresetStore().get(p[0].text)
    except KeyError:
        raise ScpiError(-224, f"there is no preset {p[0].text!r}") from None
    s.instrument.apply_settings(preset.apply(s.instrument.settings))


def _preset_names(s: ScpiSession, n: int, p: list[Param]) -> str:
    return ",".join(quote(preset.name) for preset in PresetStore().presets())


def _self_test(s: ScpiSession, n: int, p: list[Param]) -> int:
    """0 if the analysis gets a known answer right."""
    t = np.arange(10_000) * 1e-6
    found = measure("freq", T.Trace("CH1", np.sin(2 * np.pi * 1000 * t), 1e-6))
    return 0 if abs(found - 1000) < 1 else 1


def _identity(s: ScpiSession, n: int, p: list[Param]) -> str:
    info = s.instrument.device_info
    fields = (
        APP_NAME,
        info.model if info else "no device",
        (info.serial if info else "") or "0",
        __version__,
    )
    return ",".join(f.replace(",", " ").replace(";", " ") for f in fields)


# --------------------------------------------------------------------------------------
# Command table
# --------------------------------------------------------------------------------------

_POSITION = Number("div", -100, 100, name="div")
_FILTER_CORNER = Number("Hz", 1e-3, 50e6, name="Hz")
_POSITIVE_FREQUENCY = Number("Hz", 1e-3, 24e6, name="Hz")
_LEVEL = Number("V", -1e6, 1e6, name="level")
_CURSOR_LEVEL = Number("V", -1e12, 1e12, name="level")  # math traces may have any size
_SECONDS = Number("s", 0, 1000, name="s")
_PROTOCOL = Name(sorted(DECODERS), "<protocol>")
_KIND = Name(MEASUREMENTS, "<kind>")
_CHANNEL = Source(T.CHANNELS)
_AUTO = {"AUTO": 0.0}
_THEMES = ("dark", "light", "contrast", "print")

_COMMON = Group(
    "Common commands (IEEE 488.2)",
    "Every connection has its own status registers and its own error queue.",
    (
        query("*IDN", _identity, "Who are you.", "program,model,serial number,version"),
        action("*RST", _reset, "Stop, and factory settings for everything but the display and the device."),
        action("*CLS", lambda s: s.clear_status(), "Empty the error queue and the event register."),
        Command("*OPC", "Set bit 0 of the event register when the pending acquisition is complete; the query answers 1 at that moment. `:SINGle;*OPC?` is how to wait for a trigger.", lambda s, n, p: s.request_opc(), lambda s, n, p: s.wait_complete(), returns="1"),
        action("*WAI", lambda s: s.wait_complete(), "Execute the following commands only when the pending acquisition is complete."),
        action("*TRG", lambda s: s.completion.force(), "Same as `:FORCe`."),
        query("*TST", _self_test, "Quick check of the analysis. `scopestudio-cli self-test` checks everything.", "0 = passed, 1 = failed"),
        query("*ESR", lambda s, n, p: s.read_events(), "Read and clear the event register: 1 operation complete, 4 query, 8 device, 16 execution, 32 command error, 128 power on.", "<n>"),
        Command("*ESE", "Mask of events that set bit 5 of the status byte.", lambda s, n, p: s.set_mask("event_mask", p), lambda s, n, p: s.event_mask, "<n>", returns="<n>", needs=(1, 1)),
        Command("*SRE", "Mask of status bits that set bit 6 of the status byte.", lambda s, n, p: s.set_mask("service_mask", p), lambda s, n, p: s.service_mask, "<n>", returns="<n>", needs=(1, 1)),
        query("*STB", lambda s, n, p: s.status_byte, "Status byte: 4 error queue not empty, 32 event, 64 summary.", "<n>"),
        query("*OPT", lambda s, n, p: 0, "Installed options; there are none.", "0"),
        query("*LRN", lambda s, n, p: f":SYSTem:SETTings {block_text(dump_json(s.instrument.settings))}".encode(), "A command that restores the present settings.", "<command>"),
    ),
)  # fmt: skip


def block_text(text: str) -> str:
    """``text`` as an ASCII block parameter; its length counts UTF-8 bytes."""
    return f"#9{len(text.encode()):09d}{text}"


_RUN = Group(
    "Run control",
    "",
    (
        action("RUN", lambda s: s.completion.run(), "Acquire continuously."),
        action("STOP", lambda s: s.completion.stop(), "Stop; the last record stays and can be read."),
        action("SINGle", lambda s: s.completion.single(), "Arm for one acquisition. Wait for it with `*OPC?`."),
        action("{FORCe|TFORce|TRIGger:FORCe}", lambda s: s.completion.force(), "Take a record now, without a trigger."),
        action("{AUToscale|AUToset}", _autoset, "Find a set-up for the connected signals. Takes about half a second. Error -200 if there is no signal."),
        query("TRIGger:STATus", lambda s, n, p: _STATUS_WORDS[s.instrument.state], "What the instrument is doing: stopped, waiting for a trigger, triggered, running without trigger, rolling, no device, error.", "STOP|WAIT|TD|AUTO|ROLL|NODEV|ERROR"),
        query("STATus:OPERation:CONDition", lambda s, n, p: s.operation_condition, "Bit 3 (8): running. Bit 5 (32): waiting for a trigger.", "<n>"),
    ),
)  # fmt: skip


def _channel_settings() -> Iterator[Command]:
    n = {"suffixes": 2}
    yield setting("CHANnel<n>[:DISPlay]", "ch{n}.enabled", Switch(), "Channel on or off.", **n)
    yield Command("CHANnel<n>:SCALe", "Volts (or other units) per division at the probe tip. With a ×1 probe 5 mV to 5 V.", _channel_scale, _channel_scale_query, "<units>|MIN|MAX", "[MIN|MAX|DEF]", "<units>", (1, 1), (0, 1), 2, "ch{n}.volts_per_div")  # fmt: skip
    yield setting("CHANnel<n>:POSition", "ch{n}.position_div", _POSITION, "Position of the zero line above the middle of the screen in divisions.", **n)  # fmt: skip
    yield Command("CHANnel<n>:OFFSet", "The same position in units of the channel.", _channel_offset, _channel_offset_query, "<units>", returns="<units>", needs=(1, 1), suffixes=2)  # fmt: skip
    yield setting("CHANnel<n>:COUPling", "ch{n}.coupling", Words({"DC": T.Coupling.DC, "AC": T.Coupling.AC, "GND": T.Coupling.GND}), "AC is done in software unless the unit has the AC modification.", **n)  # fmt: skip
    yield setting("CHANnel<n>:PROBe", "ch{n}.probe", Number("", 1e-6, 1e6, name="factor"), "Attenuation of the probe, 10 for ×10.", **n)  # fmt: skip
    yield setting("CHANnel<n>:INVert", "ch{n}.invert", Switch(), "Turn the signal upside down.", **n)
    yield setting("CHANnel<n>:LABel", "ch{n}.label", Text(40), "Name shown at the trace.", **n)
    yield setting("CHANnel<n>:COLor", "ch{n}.color", Color(), "Colour of the trace, empty = colour of the theme.", **n)  # fmt: skip
    yield setting("CHANnel<n>:UNITs", "ch{n}.unit", Text(16), 'Unit of the channel, e.g. "A".', **n)
    yield setting("CHANnel<n>:UNITs:PERVolt", "ch{n}.unit_per_volt", Number("", -1e9, 1e9, name="factor"), "Units per volt of a current clamp or sensor, applied after the probe factor.", **n)  # fmt: skip
    yield setting("CHANnel<n>:UNITs:ZERO", "ch{n}.unit_offset", Number("", -1e9, 1e9, name="units"), "What the sensor shows at 0 V.", **n)  # fmt: skip
    yield setting("CHANnel<n>:ZERO", "ch{n}.user_offset_v", Number("V", -10, 10, name="V"), "Correction added to the reading, volts at the BNC.", **n)  # fmt: skip
    yield setting("CHANnel<n>:SKEW", "ch{n}.deskew_s", Number("s", -1, 1, name="s"), "Delay of the trace to compensate cables; positive draws it later.", **n)  # fmt: skip
    yield setting("CHANnel<n>:RANGe", "ch{n}.hw_range", Words({"AUTO": 0, "5V": 1, "2V5": 2, "1V": 5, "500MV": 10}), "Input range (±) of the ADC at the BNC. AUTO follows the scale.", **n)  # fmt: skip
    yield Command("CHANnel<n>:BANDwidth[:LIMit]", "Low-pass filter: a shortcut for the filter commands. 0 = off.", _bandwidth, _bandwidth_query, "<Hz>|OFF", returns="<Hz>", needs=(1, 1), suffixes=2)  # fmt: skip
    kinds = {
        "NONE": "none",
        "LPASs": "lowpass",
        "HPASs": "highpass",
        "BPASs": "bandpass",
        "BSTop": "bandstop",
    }
    yield setting("CHANnel<n>:FILTer:TYPE", "ch{n}.filter.kind", Words({k: T.FilterKind(v) for k, v in kinds.items()}), "Digital filter: none, low, high, band pass, band stop.", **n)  # fmt: skip
    yield setting("CHANnel<n>:FILTer:LOW", "ch{n}.filter.low_hz", _FILTER_CORNER, "Corner of the high pass, lower corner of the band filters.", **n)  # fmt: skip
    yield setting("CHANnel<n>:FILTer:HIGH", "ch{n}.filter.high_hz", _FILTER_CORNER, "Corner of the low pass, upper corner of the band filters.", **n)  # fmt: skip
    yield setting(
        "CHANnel<n>:FILTer:ORDer", "ch{n}.filter.order", Integer(1, 12), "Order of the filter.", **n
    )
    yield setting(
        "CHANnel<n>:FILTer:DESign", "ch{n}.filter.design", Name(DESIGNS), "Shape of the filter.", **n
    )
    yield setting(
        "CHANnel<n>:FILTer:ZPHase", "ch{n}.filter.zero_phase", Switch(), "Filter without delay.", **n
    )


_CHANNELS = Group("Channels", "`<n>` is 1 or 2.", tuple(_channel_settings()))

_TIMEBASE = Group(
    "Time base",
    "",
    (
        setting("TIMebase[:MAIN]:SCALe", "timebase.seconds_per_div", Number("s", 5e-9, 1000, name="s"), "Seconds per division."),
        setting("TIMebase:{DELay|OFFSet}", "trigger.delay_s", Number("s", -1e4, 1e4, name="s"), "Time between the trigger event and t = 0."),
        setting("{TIMebase|TRIGger}:POSition", "trigger.position", Number("%", 0, 1, factor=100, name="percent"), "Place of the trigger on the screen: 0 = left edge, 50 = middle, 100 = right edge."),
        setting("TIMebase:SRATe", "timebase.sample_rate", Number("S/s", 1, 48e6, words=_AUTO, name="S/s"), "Wanted sample rate; 0 = AUTO. `:ACQuire:SRATe?` tells the real one."),
        setting("TIMebase:POINts", "timebase.record_length", Integer(100, 16 * 1024 * 1024, "pts", words=_AUTO), "Wanted samples per channel; 0 = AUTO."),
        setting("TIMebase:ROLL", "timebase.roll", Words({"AUTO": "auto", "ON": "on", "OFF": "off"}), "Roll mode; AUTO rolls from 200 ms per division on."),
        setting("TIMebase:VIEW", "timebase.view_offset_s", Number("s", -1e6, 1e6, name="s"), "How far the screen is moved along a stopped record; 0 = around the trigger. The next acquisition sets it back."),
        setting("TIMebase:ZOOM[:STATe]", "timebase.zoom_enabled", Switch(), "Zoom window."),
        setting("TIMebase:ZOOM:CENTer", "timebase.zoom_center", Number("s", -1e6, 1e6, name="s"), "Middle of the zoom window relative to the trigger."),
        setting("TIMebase:ZOOM:SCALe", "timebase.zoom_seconds_per_div", Number("s", 1e-12, 1000, name="s"), "Seconds per division of the zoom window."),
    ),
)  # fmt: skip

_TRIGGER_TYPES = {
    "EDGE": "edge", "PULSe": "pulse", "RUNT": "runt", "WINDow": "window", "SLOPe": "slope", "TIMeout": "timeout",
    "INTerval": "interval", "NEDGe": "nth_edge", "PATTern": "pattern", "SERial": "serial", "VIDeo": "video",
}  # fmt: skip
_SLOPES = Words({"RISing": T.Slope.RISING, "FALLing": T.Slope.FALLING, "EITHer": T.Slope.EITHER})
_CONDITIONS = Words(
    {
        "LESS": T.TimeCondition.LESS, "GREater": T.TimeCondition.GREATER, "EQUal": T.TimeCondition.EQUAL,
        "INSide": T.TimeCondition.INSIDE, "OUTSide": T.TimeCondition.OUTSIDE,
    }
)  # fmt: skip
_PATTERN = Words({"X": "X", "H": "H", "L": "L", "R": "R", "F": "F"})

_TRIGGER = Group(
    "Trigger",
    "The scope has no trigger hardware; all types run in software on the sample stream. Every type uses the common "
    "settings that make sense for it: source, slope or polarity, level(s) and the time condition.",
    (
        setting("TRIGger:TYPE", "trigger.type", Words({k: T.TriggerType(v) for k, v in _TRIGGER_TYPES.items()}), "What to trigger on."),
        setting("TRIGger:MODE", "trigger.mode", Words({"AUTO": T.TriggerMode.AUTO, "NORMal": T.TriggerMode.NORMAL, "SINGle": T.TriggerMode.SINGLE, "FREE": T.TriggerMode.FREE}), "AUTO runs without a trigger after a while, NORMal waits, SINGle stops after one record, FREE does not look for triggers."),
        setting("TRIGger[:EDGE]:SOURce", "trigger.source", Source(SOURCES[:6]), "Trace to look at."),
        setting("TRIGger[:EDGE]:{SLOPe|POLarity}", "trigger.slope", _SLOPES, "Edge, or polarity of pulses: RISing = positive."),
        setting("TRIGger[:EDGE]:LEVel[:HIGH]", "trigger.level", _LEVEL, "Trigger level in units of the source; the upper one for runt, window and slope."),
        setting("TRIGger:LEVel:LOW", "trigger.level2", _LEVEL, "Lower level for runt, window and slope."),
        action("TRIGger:LEVel:HALF", _half_level, "Set the level to the middle of the present waveform."),
        setting("TRIGger[:EDGE]:COUPling", "trigger.coupling", Words({"DC": T.TriggerCoupling.DC, "AC": T.TriggerCoupling.AC, "LFReject": T.TriggerCoupling.LF_REJECT, "HFReject": T.TriggerCoupling.HF_REJECT, "NOISereject": T.TriggerCoupling.NOISE_REJECT}), "What the trigger sees of the signal."),
        setting("TRIGger:HYSTeresis", "trigger.hysteresis_div", Number("div", 0, 8, name="div"), "How far the signal must leave the level before it can trigger again."),
        setting("TRIGger:HOLDoff", "trigger.holdoff_s", _SECONDS, "Shortest time between two triggers."),
        setting("TRIGger:AUTO:TIMeout", "trigger.auto_timeout_s", Number("s", 1e-3, 1000, name="s"), "How long the AUTO mode waits for a trigger."),
        setting("TRIGger:TIME:CONDition", "trigger.condition", _CONDITIONS, "Time condition of pulse, runt, slope, interval and pattern. INSide and OUTSide use both limits, the others the lower one."),
        setting("TRIGger:TIME[:LOWer]", "trigger.time_min", _SECONDS, "Time limit; also the pause for timeout and Nth edge."),
        setting("TRIGger:TIME:UPPer", "trigger.time_max", _SECONDS, "Second time limit."),
        setting("TRIGger:WINDow:CROSsing", "trigger.window_enter", Words({"ENTer": True, "LEAVe": False}), "Window: trigger on entering or on leaving the range between the levels."),
        setting("TRIGger:NEDGe:COUNt", "trigger.nth", Integer(1, 1_000_000), "Nth edge after a pause."),
        setting("TRIGger:PATTern:CHANnel1", "trigger.pattern_ch1", _PATTERN, "High, low, don't care, rising or falling edge."),
        setting("TRIGger:PATTern:CHANnel2", "trigger.pattern_ch2", _PATTERN, "The same for channel 2."),
        setting("TRIGger:PATTern:LEVel1", "trigger.level_ch1", _LEVEL, "Logic level of channel 1 for the pattern."),
        setting("TRIGger:PATTern:LEVel2", "trigger.level_ch2", _LEVEL, "Logic level of channel 2 for the pattern."),
        setting("TRIGger:PATTern:WHEN", "trigger.pattern_entry", Words({"ENTRy": True, "EXIT": False}), "Trigger when the pattern begins or when it ends."),
        setting("TRIGger:VIDeo:STANdard", "trigger.video_standard", Name(("PAL", "NTSC")), "Television standard."),
        setting("TRIGger:VIDeo:LINE", "trigger.video_line", Integer(-2, 625, words={"ANY": 0, "ODD": -1, "EVEN": -2}), "Line number, any line, or the start of a field (-1 = odd, -2 = even)."),
        Command("TRIGger:SERial:PROTocol", "Protocol for the serial trigger; a new one resets its options.", _serial_protocol, lambda s, n, p: s.instrument.settings.trigger.serial.protocol, "<protocol>", returns="<protocol>", needs=(1, 1), path="trigger.serial.protocol", kind=_PROTOCOL),
        Command("TRIGger:SERial:EVENt", "What to look for, see the list of protocols.", _serial_event, lambda s, n, p: s.instrument.settings.trigger.serial.event, "<event>", returns="<event>", needs=(1, 1), path="trigger.serial.event"),
        setting("TRIGger:SERial:VALue", "trigger.serial.value", Integer(-1, 2**63 - 1, words={"ANY": -1}), "Value of the data or address; -1 = any."),
        setting("TRIGger:SERial:MASK", "trigger.serial.mask", Integer(0, 2**63 - 1), "Bits of the value that count, e.g. `#HF0`."),
        *_entry_commands("TRIGger:SERial", "trigger.serial", lambda s, n: s.instrument.settings.trigger.serial.protocol, 0),
    ),
)  # fmt: skip


def _plan_value(name: str) -> Handler:
    return lambda s, n, p: getattr(s.instrument.engine.plan, name)


_ACQUIRE = Group(
    "Acquisition",
    "",
    (
        setting("ACQuire:{TYPE|MODE}", "acquisition.mode", Words({"SAMPle": T.AcqMode.SAMPLE, "NORMal": T.AcqMode.SAMPLE, "PEAK": T.AcqMode.PEAK, "HRESolution": T.AcqMode.HIRES, "AVERage": T.AcqMode.AVERAGE, "ENVelope": T.AcqMode.ENVELOPE, "ETS": T.AcqMode.ETS}), "Plain samples (both words), peak detect, high resolution, average, envelope, equivalent-time sampling."),
        setting("ACQuire:AVERage:COUNt", "acquisition.average_count", Integer(2, 65536), "Records in an average."),
        setting("ACQuire:HRESolution:BITS", "acquisition.hires_bits", Number("", 0, 8, words=_AUTO, name="bits"), "Bits to gain by high resolution; 0 = AUTO."),
        setting("ACQuire:ENVelope:COUNt", "acquisition.envelope_count", Integer(0, 65536, words={"INFinite": 0}), "Records in an envelope; 0 = infinite."),
        setting("ACQuire:SEGMents", "acquisition.segments", Integer(1, 10_000), "Fill this many segments, then stop; 1 = off."),
        query("ACQuire:SRATe", _plan_value("effective_rate"), "Sample rate that is really used, after decimation.", "<S/s>"),
        query("ACQuire:POINts", _plan_value("record_samples"), "Samples per channel of a record while running.", "<n>"),
        query("ACQuire:NOTes", lambda s, n, p: ",".join(quote(note) for note in s.instrument.engine.plan.notes) or '""', "Why the acquisition differs from what was asked for.", "<string>,..."),
        query("ACQuire:STATistics", lambda s, n, p: dump_json(s.instrument.engine.statistics).encode(), "Frames and triggers per second, link quality, losses.", "<JSON>"),
        setting("ACQuire:HISTory:DEPTh", "acquisition.history_depth", Integer(0, 100_000), "Records to remember."),
        query("ACQuire:HISTory:COUNt", lambda s, n, p: len(s.instrument.engine.history), "Records in the history.", "<n>"),
        Command("ACQuire:HISTory:SHOW", "Stop and show a record of the history: 1 = newest.", _show_history, None, "<n>", needs=(1, 1)),
    ),
)  # fmt: skip


def _waveform_commands() -> tuple[Command, ...]:
    def choice(name: str, kind: Kind) -> tuple[Handler, Handler]:
        def write(s: ScpiSession, n: int, p: list[Param]) -> None:
            setattr(s.wave, name, kind.parse(p[0]))

        return write, lambda s, n, p: kind.format(getattr(s.wave, name))

    def local(header: str, name: str, kind: Kind, text: str) -> Command:
        write, read = choice(name, kind)
        return Command(header, text, write, read, kind.syntax, returns=kind.answer, needs=(1, 1), kind=kind)

    def scale(name: str) -> Handler:
        return lambda s, n, p: getattr(s.coded_wave(), name)

    index = Integer(1, 1_000_000_000, words={"MAXimum": 0})
    return (
        local("WAVeform:SOURce", "source", Source(), "Trace to read."),
        local("WAVeform:FORMat", "format", Words({"ASCii": "ascii", "BYTE": "byte", "WORD": "word", "REAL": "real"}), "Numbers as text, unsigned 8-bit or 16-bit codes, or 32-bit floating point."),
        local("WAVeform:BORDer", "big_endian", Words({"LSBFirst": False, "MSBFirst": True}), "Byte order of WORD and REAL. PCs and PyVISA want LSBFirst, the default."),
        local("WAVeform:TYPE", "part", Words({"NORMal": "y", "MINimum": "y_min", "MAXimum": "y_max"}), "Samples, or the lower or upper envelope of peak detect and envelope mode."),
        local("WAVeform:RANGe", "range", Words({"SCReen": "screen", "RECord": "record"}), "What the screen shows, or the whole record. After a stop that is everything in the memory, up to 4 million samples, or the whole record if a longer one is chosen."),
        local("WAVeform:STARt", "start", Integer(1, 1_000_000_000), "First sample of the range, counted from 1."),
        local("WAVeform:STOP", "stop", index, "Last sample; 0 = MAX = end of the range."),
        local("WAVeform:POINts", "points", index, "Send at most this many points by leaving out samples; 0 = MAX = all."),
        query("WAVeform:PREamble", lambda s, n, p: s.preamble(), "Everything needed to convert the data, see above.", "<format>,<type>,<points>,<count>,<xinc>,<xorigin>,<xref>,<yinc>,<yorigin>,<yref>"),
        query("WAVeform:DATA", lambda s, n, p: s.waveform_data(), "The samples.", "<block> or numbers separated by commas"),
        query("WAVeform:XINCrement", scale("x_increment"), "Seconds between two points.", "<s>"),
        query("WAVeform:XORigin", scale("x_origin"), "Time of the first point; the trigger is at 0.", "<s>"),
        query("WAVeform:YINCrement", scale("y_increment"), "Units per code of BYTE and WORD.", "<units>"),
        query("WAVeform:YORigin", scale("y_origin"), "Value of the reference code.", "<units>"),
        query("WAVeform:YREFerence", scale("y_reference"), "Reference code.", "<n>"),
        query("WAVeform:UNITs", lambda s, n, p: quote(s.trace(s.wave.source).unit), "Unit of the values.", "<string>"),
    )  # fmt: skip


_WAVEFORM = Group(
    "Waveform data",
    """These settings belong to the connection. Stop the scope before reading (`:STOP` or `:SINGle;*OPC?`), so that
preamble, data and measurements describe the same record.

* `ASCii`: numbers separated by commas; a missing sample is `9.91E37`.
* `REAL`: block of 32-bit floating-point numbers in units of the trace; a missing sample is NaN.
* `BYTE`, `WORD`: block of unsigned codes. `value = (code - yreference) * yincrement + yorigin`. Code 0 marks a missing
  sample. `BYTE` loses nothing for plain 8-bit records, because one code is one step of the ADC; use `WORD` or `REAL`
  for high resolution, averages, filtered traces and math.

A block is `#9`, nine digits with the number of bytes, the bytes, and a line feed.

Preamble fields: format (0 BYTE, 1 WORD, 2 REAL, 4 ASCii), type (0 samples, 1 minimum, 2 maximum), points, number of
averages, seconds per point, time of the first point, index of that point (always 0), then the three numbers of the
formula above. `time = xorigin + (index - xreference) * xincrement`.""",
    _waveform_commands(),
)


_MEASURE = Group(
    "Measurements",
    "`:MEASure:VPP? CH1` measures the newest record at once; nothing has to be switched on. The kinds are listed below. "
    "A value that cannot be measured is `9.91E37`. Measurements with statistics are added as items first.",
    (
        query("MEASure[:VALue]", _measure, "Measure at once. `<kind>` may also be part of the header: `:MEASure:VPP? CH2`.", "<number>", "<kind>[,<source>[,<source2>]]", (1, 3)),
        query("MEASure:CATalog", lambda s, n, p: ",".join(MEASUREMENTS), "All kinds of measurements.", "<kind>,..."),
        Command("MEASure:ITEM", "Add a measurement with statistics to the display; the query gives its present value.", _add_item, lambda s, n, p: _find_item(s, p).value, "<kind>[,<source>[,<source2>]]", "<kind>[,<source>[,<source2>]]", "<number>", (1, 3), (1, 3)),
        query("MEASure:STATistic:ITEM", _item_statistic, "Statistics of an item.", "<number>", f"{_STATISTICS.syntax},<kind>[,<source>[,<source2>]]", (2, 4)),
        action("MEASure:STATistic:RESet", lambda s: s.instrument.reset_statistics(), "Start all statistics again."),
        setting("MEASure:STATistic[:STATe]", "analysis.statistics", Switch(), "Collect statistics."),
        query("MEASure:LIST", _list_items, "The items.", "<JSON>"),
        Command("MEASure:CLEar", "Remove all items, or the one with this number.", _clear_items, None, "[<n>]", needs=(0, 1)),
        setting("MEASure:GATE", "analysis.gate", Words({"SCReen": "screen", "ZOOM": "zoom", "CURSors": "cursors", "RECord": "record"}), "Part of the record that is measured."),
        Command("MEASure:THResholds", "Lower, middle and upper threshold in percent of the amplitude, for edges and widths.", _thresholds, _thresholds_query, "<low>,<middle>,<high>", returns="<low>,<middle>,<high>", needs=(3, 3), path="analysis.threshold_low analysis.threshold_mid analysis.threshold_high"),
    ),
)  # fmt: skip


def _math_commands() -> Iterator[Command]:
    n = {"suffixes": 4}
    yield setting("MATH<n>[:DISPlay]", "math.{i}.enabled", Switch(), "Math trace on or off.", **n)
    yield setting("MATH<n>:{EXPRession|DEFine}", "math.{i}.expression", Expression(2000), 'What to compute, e.g. `"CH1 * CH2"`. Mistakes are reported at once.', **n)  # fmt: skip
    yield setting("MATH<n>:SCALe", "math.{i}.units_per_div", Number("", 1e-15, 1e15, name="units"), "Units per division.", **n)  # fmt: skip
    yield setting("MATH<n>:POSition", "math.{i}.position_div", _POSITION, "Position of the zero line in divisions.", **n)  # fmt: skip
    yield setting(
        "MATH<n>:UNITs", "math.{i}.unit", Text(16), "Unit; empty = worked out from the expression.", **n
    )
    yield setting("MATH<n>:LABel", "math.{i}.label", Text(40), "Name shown at the trace.", **n)
    yield setting("MATH<n>:COLor", "math.{i}.color", Color(), "Colour, empty = colour of the theme.", **n)
    yield query("MATH<n>:ERRor", lambda s, n, p: quote(s.result().errors.get(f"MATH{n}", "")), "Why there is no trace.", "<string>", suffixes=4)  # fmt: skip


_MATH = Group(
    "Math channels",
    "`<n>` is 1 to 4. The functions are described in the manual.",
    tuple(_math_commands()),
)

_SPECTRUM = Group(
    "Spectrum",
    "`FFT` may be written instead of `SPECtrum`. Queries work without the spectrum being displayed; `<source>` is the "
    "first spectrum source unless given.",
    (
        setting("{SPECtrum|FFT}[:STATe]", "spectrum.enabled", Switch(), "Compute and show the spectrum with every record."),
        Command("{SPECtrum|FFT}:SOURce", "One or more traces.", _spectrum_sources, lambda s, n, p: ",".join(s.instrument.settings.spectrum.sources), "<source>,...", returns="<source>,...", needs=(1, 10), path="spectrum.sources"),
        setting("{SPECtrum|FFT}:WINDow", "spectrum.window", Name(WINDOWS), "Window function."),
        setting("{SPECtrum|FFT}:UNITs", "spectrum.units", Name(SPECTRUM_UNITS), "Unit of the level."),
        setting("{SPECtrum|FFT}:LOAD", "spectrum.dbm_ohms", Number("ohm", 1e-3, 1e9, name="ohm"), "Resistance for dBm."),
        setting("{SPECtrum|FFT}:POINts", "spectrum.fft_size", Integer(16, 1 << 22, "pts", words=_AUTO), "Length of the transform; 0 = AUTO = the whole record."),
        setting("{SPECtrum|FFT}:DCRemove", "spectrum.remove_dc", Switch(), "Leave out the mean value."),
        setting("{SPECtrum|FFT}:AVERage[:TYPE]", "spectrum.average", Words({"OFF": "off", "RMS": "rms", "EXPonential": "exponential", "PEAKhold": "peak_hold"}), "Averaging of spectra."),
        setting("{SPECtrum|FFT}:AVERage:COUNt", "spectrum.average_count", Integer(1, 10_000), "Spectra in an average."),
        setting("{SPECtrum|FFT}:FREQuency:STARt", "spectrum.start_hz", Number("Hz", 0, 24e6, name="Hz"), "Left edge of the display and lower limit for peaks."),
        setting("{SPECtrum|FFT}:FREQuency:STOP", "spectrum.stop_hz", Number("Hz", 0, 24e6, name="Hz"), "Right edge; 0 = half the sample rate."),
        setting("{SPECtrum|FFT}:FREQuency:SCALe", "spectrum.log_frequency", Words({"LINear": False, "LOGarithmic": True}), "Frequency axis."),
        setting("{SPECtrum|FFT}:RLEVel", "spectrum.ref_level_db", Number("dB", -300, 300, name="dB"), "Level at the top of the display."),
        setting("{SPECtrum|FFT}:SCALe", "spectrum.db_per_div", Number("dB", 0.1, 100, name="dB"), "Decibels per division."),
        setting("{SPECtrum|FFT}:PEAK:COUNt", "spectrum.peak_count", Integer(0, 100), "Peaks to list."),
        setting("{SPECtrum|FFT}:PEAK:THReshold", "spectrum.peak_threshold_db", Number("dB", -300, 300, name="dB"), "Smallest peak, relative to the largest."),
        query("{SPECtrum|FFT}:PEAK[:DATA]", _spectrum_peaks, "The strongest peaks, strongest first.", "<Hz>,<level>,<Hz>,<level>,...", "[<source>]", (0, 1)),
        query("{SPECtrum|FFT}:DATA", _spectrum_data, "Levels from 0 Hz to half the sample rate, as text or as a block of REAL as chosen with `:WAVeform:FORMat`.", "<numbers> or <block>", "[<source>]", (0, 1)),
        query("{SPECtrum|FFT}:XINCrement", lambda s, n, p: _spectrum(s, p).df, "Hertz between two points.", "<Hz>", "[<source>]", (0, 1)),
        query("{SPECtrum|FFT}:QUALity", _spectrum_quality(""), "All quality figures with a list of harmonics.", "<JSON>", "[<source>]", (0, 1)),
        query("{SPECtrum|FFT}:THD", _spectrum_quality("thd_db"), "Total harmonic distortion in dBc.", "<dB>", "[<source>]", (0, 1)),
        query("{SPECtrum|FFT}:THDN", _spectrum_quality("thd_n_db"), "The same with noise.", "<dB>", "[<source>]", (0, 1)),
        query("{SPECtrum|FFT}:SNR", _spectrum_quality("snr_db"), "Signal-to-noise ratio.", "<dB>", "[<source>]", (0, 1)),
        query("{SPECtrum|FFT}:SINad", _spectrum_quality("sinad_db"), "Signal to noise and distortion.", "<dB>", "[<source>]", (0, 1)),
        query("{SPECtrum|FFT}:SFDR", _spectrum_quality("sfdr_db"), "Distance to the strongest spur.", "<dB>", "[<source>]", (0, 1)),
        query("{SPECtrum|FFT}:ENOB", _spectrum_quality("enob"), "Effective number of bits.", "<bits>", "[<source>]", (0, 1)),
    ),
)  # fmt: skip


def _decode_commands() -> Iterator[Command]:
    n = {"suffixes": MAX_DECODERS}
    yield query(
        "DECode:CATalog", lambda s, n, p: ",".join(sorted(DECODERS)), "All protocols.", "<protocol>,..."
    )
    yield query(
        "DECode:COUNt", lambda s, n, p: len(s.instrument.settings.decoders), "Number of decoders.", "<n>"
    )
    yield Command("DECode<n>:PROTocol", "Protocol of a decoder. The next free number adds a decoder.", _set_decoder, lambda s, n, p: s.decoder(n).protocol, "<protocol>", returns="<protocol>", needs=(1, 1), **n)  # fmt: skip
    yield Command("DECode<n>:DELete", "Remove a decoder; those behind it move up.", _delete_decoder, **n)
    yield setting("DECode<n>[:STATe]", "decoders.{i}.enabled", Switch(), "Decoder on or off.", **n)
    yield setting("DECode<n>:LABel", "decoders.{i}.label", Text(40), "Name shown at the decoded data.", **n)
    yield from _entry_commands("DECode<n>", "decoders.{i}", _decoder_protocol, MAX_DECODERS)
    yield query("DECode<n>:DATA", _decode_data, 'Decoded data of the newest record. `<rows>` limits it to some of bits, data, frame and warning, e.g. `"data|warning"`.', "<JSON>", "[<rows>]", (0, 1), **n)  # fmt: skip
    yield query("DECode<n>:TEXT", lambda s, n, p: ",".join(quote(a.text) for a in _decoded(s, n) if a.row.partition("/")[0] == "data") or '""', "Text of the data row.", "<string>,...", **n)  # fmt: skip
    yield query("DECode<n>:ERRors", lambda s, n, p: sum(a.error for a in _decoded(s, n)), "Number of protocol errors in the newest record.", "<n>", **n)  # fmt: skip


_DECODE = Group(
    "Protocol decoders",
    "`<n>` is 1 to 8. Protocols, lines, options and trigger events are listed below.",
    tuple(_decode_commands()),
)

_MASK = Group(
    "Mask test",
    "",
    (
        setting("MASK[:STATe]", "mask.enabled", Switch(), "Test every trigger."),
        setting("MASK:SOURce", "mask.source", Source(SOURCES[:6]), "Trace to test."),
        setting("MASK:X", "mask.x_div", Number("div", 0, 5, name="div"), "Horizontal tolerance of `:MASK:CREate`."),
        setting("MASK:Y", "mask.y_div", Number("div", 0, 8, name="div"), "Vertical tolerance of `:MASK:CREate`."),
        action("MASK:CREate", _create_mask, "Make a mask around the present waveform."),
        action("MASK:CLEar", lambda s: s.instrument.set_mask(None), "Remove the mask."),
        Command("MASK:DATA", "The mask as JSON, the content of a mask file.", _mask_data, _mask_data_query, "<JSON>", returns="<JSON>", needs=(1, 1)),
        query("MASK:COUNt", lambda s, n, p: f"{s.instrument.mask_counters.passed},{s.instrument.mask_counters.failed}", "Records that passed and failed.", "<passed>,<failed>"),
        action("MASK:RESet", lambda s: s.instrument.reset_mask_counters(), "Set both counters to zero."),
        query("MASK:VERDict", _mask_result, "Verdict on the newest record.", "PASS|FAIL|NONE"),
        setting("MASK:FAIL:STOP", "mask.stop_on_fail", Switch(), "Stop at the first failure."),
        setting("MASK:FAIL:BEEP", "mask.beep_on_fail", Switch(), "Beep at every failure (program window only)."),
        setting("MASK:FAIL:SAVE", "mask.save_on_fail", Switch(), "Save failing records (program window only)."),
    ),
)  # fmt: skip


def _cursor_difference(first: str, second: str, inverse: bool = False) -> Handler:
    def read(s: ScpiSession, n: int, p: list[Param]) -> float:
        c = s.instrument.settings.cursors
        delta = getattr(c, second) - getattr(c, first)
        if not inverse:
            return delta
        return 1 / delta if delta else math.inf

    return read


_CURSOR = Group(
    "Cursors",
    "",
    (
        setting("CURSor:MODE", "cursors.mode", Words({"OFF": "off", "TIME": "time", "VOLTage": "voltage", "BOTH": "both", "TRACk": "track"}), "Kind of cursors."),
        setting("CURSor:SOURce", "cursors.source", Source(), "Trace of the voltage cursors."),
        setting("CURSor:X1", "cursors.t1", Number("s", -1e6, 1e6, name="s"), "First time cursor relative to the trigger."),
        setting("CURSor:X2", "cursors.t2", Number("s", -1e6, 1e6, name="s"), "Second time cursor."),
        setting("CURSor:Y1", "cursors.y1", _CURSOR_LEVEL, "First level cursor."),
        setting("CURSor:Y2", "cursors.y2", _CURSOR_LEVEL, "Second level cursor."),
        query("CURSor:XDELta", _cursor_difference("t1", "t2"), "X2 - X1.", "<s>"),
        query("CURSor:YDELta", _cursor_difference("y1", "y2"), "Y2 - Y1.", "<units>"),
        query("CURSor:FREQuency", _cursor_difference("t1", "t2", True), "1 / (X2 - X1).", "<Hz>"),
    ),
)  # fmt: skip

_DISPLAY = Group(
    "Display",
    "",
    (
        setting("DISPlay:INTERPolation", "display.interpolation", Words({"SINC": T.Interpolation.SINC, "LINear": T.Interpolation.LINEAR, "STEP": T.Interpolation.STEP, "DOTS": T.Interpolation.DOTS}), "How samples are connected."),
        setting("DISPlay:DOTS", "display.dots", Switch(), "Mark every sample."),
        setting("DISPlay:PERSistence[:MODE]", "display.persistence", Words({"OFF": "off", "PHOSphor": "phosphor", "INFinite": "infinite"}), "Persistence of old traces."),
        setting("DISPlay:PERSistence:TIME", "display.persistence_seconds", Number("s", 0.01, 3600, name="s"), "Time in which old traces fade."),
        setting("DISPlay:PALette", "display.color_grade", Name(PALETTES), "Colours of the persistence."),
        setting("DISPlay:INTensity", "display.intensity", Number("%", 0, 1, factor=100, name="percent"), "Brightness of the traces."),
        setting("DISPlay:LINE:WIDTh", "display.line_width", Number("", 0.5, 10, name="pixels"), "Width of the traces."),
        setting("DISPlay:ANTialias", "display.antialias", Switch(), "Smooth lines."),
        setting("DISPlay:GRID", "display.grid", Words({"FULL": "full", "HALF": "half", "CROSs": "cross", "NONE": "none"}), "Style of the grid."),
        setting("DISPlay:GRID:INTensity", "display.grid_intensity", Number("%", 0, 1, factor=100, name="percent"), "Brightness of the grid."),
        setting("DISPlay:THEMe", "display.theme", Name(_THEMES), "Colours of the program."),
        setting("DISPlay:MEASurements", "display.show_measurements", Switch(), "Measurements on the screen."),
        setting("DISPlay:TMARker", "display.show_trigger_marker", Switch(), "Trigger markers on the screen."),
        setting("DISPlay:XY[:STATe]", "display.xy_mode", Switch(), "XY mode."),
        setting("DISPlay:XY:XSOurce", "xy.x", Source(), "Horizontal trace of the XY mode."),
        setting("DISPlay:XY:YSOurce", "xy.y", Source(), "Vertical trace of the XY mode."),
        setting("DISPlay:XY:COMPonent[:STATe]", "xy.component_test", Switch(), "Component test: the vertical trace is the voltage across a series resistor and is shown as a current."),
        setting("DISPlay:XY:COMPonent:RESistance", "xy.series_ohm", Number("ohm", 1e-3, 1e9, name="ohm"), "Series resistor of the component test."),
        setting("DISPlay:XY:COMPonent:CIRCuit", "xy.circuit", Words({"LOW": "low", "HIGH": "high", "DIRect": "direct"}), "Where the resistor sits: to ground, to the source, or the vertical trace is its voltage drop."),
        query("{HCOPy|DISPlay}:DATA", lambda s, n, p: s.screenshot_block(), "Picture of the screen. Needs the program window.", "<block with a PNG file>"),
    ),
)  # fmt: skip


def _reference_commands() -> Iterator[Command]:
    n = {"suffixes": 4}
    yield Command("REFerence<n>:SAVE", "Keep a copy of a trace as reference.", _save_reference, None, "<source>", needs=(1, 1), **n)  # fmt: skip
    yield Command("REFerence<n>:CLEar", "Delete the reference.", _clear_reference, **n)  # fmt: skip
    yield query("REFerence<n>:VALid", lambda s, n, p: f"REF{n}" in s.instrument.references, "Is there a reference?", "0|1", **n)  # fmt: skip
    yield setting("REFerence<n>[:DISPlay]", "references.{i}.visible", Switch(), "Show the reference.", **n)
    yield setting("REFerence<n>:SCALe", "references.{i}.units_per_div", Number("", 1e-15, 1e15, words=_AUTO, name="units"), "Units per division; 0 = AUTO = as recorded.", **n)  # fmt: skip
    yield setting("REFerence<n>:POSition", "references.{i}.position_div", _POSITION, "Position of the zero line in divisions.", **n)  # fmt: skip
    yield setting("REFerence<n>:SKEW", "references.{i}.time_offset_s", Number("s", -1e6, 1e6, name="s"), "Shift in time.", **n)  # fmt: skip
    yield setting("REFerence<n>:LABel", "references.{i}.label", Text(40), "Name shown at the trace.", **n)


_REFERENCE = Group("Reference traces", "`<n>` is 1 to 4.", tuple(_reference_commands()))

_ANALYSIS = Group(
    "Power, jitter and frequency response",
    "The queries evaluate the newest record with these settings and answer in JSON, except for the frequency response.",
    (
        setting("POWer:VOLTage", "power.voltage", Source(), "Voltage trace."),
        setting("POWer:CURRent", "power.current", Source(), "Current trace."),
        setting("POWer:FREQuency", "power.frequency_hz", Number("Hz", 0.01, 1e6, words=_AUTO, name="Hz"), "Fundamental; 0 = AUTO. Set it for PWM-driven loads."),
        setting("POWer:CLASs", "power.iec_class", Words({**{name: name for name in IEC_CLASSES}, "NONE": ""}), "Class of the IEC 61000-3-2 limits."),
        setting("POWer:RATed", "power.rated_power_w", Number("W", 0, 1e6, name="W"), "Rated power for class C and D."),
        setting("POWer:RDSon", "power.on_resistance_ohm", Number("ohm", 0, 1e6, name="ohm"), "On-resistance of a switch for its conduction loss."),
        query("POWer:DATA", _power, "Active, apparent and reactive power, power factor, harmonics and more.", "<JSON>"),
        setting("JITTer:SOURce", "jitter.source", Source(), "Trace to examine."),
        setting("JITTer:TYPE", "jitter.kind", Words({"TIE": "tie", "PERiod": "period", "CYCLe": "cycle", "HALF": "half", "EYE": "eye"}), "Time interval error, period, cycle to cycle, half period, eye diagram."),
        setting("JITTer:INTerval", "jitter.unit_interval_s", Number("s", 1e-9, 1000, words=_AUTO, name="s"), "Unit interval; 0 = AUTO = from the edges."),
        setting("JITTer:LOOP", "jitter.loop_hz", Number("Hz", 1e-3, 1e6, words={"OFF": 0.0}, name="Hz"), "Loop bandwidth of the ideal clock; it follows slower changes. 0 = OFF = constant frequency."),
        setting("JITTer:EYE:MASK[:STATe]", "jitter.eye_mask", Switch(), "Count the samples inside a hexagon in the middle of the eye."),
        setting("JITTer:EYE:MASK:WIDTh", "jitter.eye_mask_width", Number("%", 0.05, 1, factor=100, name="percent"), "Width of the hexagon in percent of the unit interval."),
        setting("JITTer:EYE:MASK:HEIGht", "jitter.eye_mask_height", Number("%", 0.05, 1, factor=100, name="percent"), "Height of the hexagon in percent of the amplitude."),
        query("JITTer:DATA", _jitter, "Mean, RMS and peak-to-peak jitter, or the figures of the eye.", "<JSON>"),
        setting("BODE:REFerence", "bode.reference", Source(), "Input of the device under test."),
        setting("BODE:OUTPut", "bode.output", Source(), "Output of the device under test."),
        query("BODE:MEASure", _bode_point, "Gain and phase of the newest record at one frequency.", "<Hz>,<dB>,<degrees>", "<Hz>", (1, 1)),
        setting("BODE:STARt", "bode.start_hz", _POSITIVE_FREQUENCY, "First frequency of a sweep (program window)."),
        setting("BODE:STOP", "bode.stop_hz", _POSITIVE_FREQUENCY, "Last frequency of a sweep."),
        setting("BODE:POINts", "bode.points", Integer(2, 2000), "Points of a sweep."),
        setting("BODE:SPACing", "bode.logarithmic", Words({"LOGarithmic": True, "LINear": False}), "Spacing of the points."),
        setting("BODE:AMPLitude", "bode.amplitude", Number("%", 0, 1, factor=100, name="percent"), "Level of the sound card."),
        setting("BODE:DEVice", "bode.sound_device", Text(), "Sound card, empty = system default."),
        setting("BODE:EXTernal", "bode.external_source", Switch(), "An external generator supplies the signal."),
    ),
)  # fmt: skip

_DEVICE = Group(
    "Device and calibration output",
    "",
    (
        query("DEVice:INFO", _device_info, "Model, serial number, firmware and source of the calibration; null without device.", "<JSON>"),
        query("DEVice:CATalog", _device_catalog, "All attached oscilloscopes and the demo device.", "<JSON>"),
        Command("DEVice:CONNect", "Connect the first oscilloscope, one with a serial number, or the demo device. Takes about two seconds after plugging in.", _connect, None, 'AUTO|DEMO|"<serial>"', needs=(1, 1)),
        query("DEVice:LINK", lambda s, n, p: s.instrument.engine.statistics.link_quality, "Received divided by expected samples; 1 = nothing lost, 0 = unknown.", "<number>"),
        setting("DEVice:ACMod", "device.has_ac_mod", Switch(), "The unit has the AC coupling modification."),
        setting("DEVice:STReam", "device.stream_mode", Words({"AUTO": "auto", "CONTinuous": "continuous", "BURSt": "burst"}), "How samples are fetched."),
        setting("DEVice:EXPerimental", "device.allow_experimental_rates", Switch(), "Allow 48 MS/s in short blocks."),
        setting("DEVice:TRANsfer:SIZE", "device.transfer_size", Integer(512, 1 << 24, words=_AUTO), "Bytes per USB transfer; 0 = AUTO."),
        setting("DEVice:TRANsfer:COUNt", "device.transfer_count", Integer(1, 256, words=_AUTO), "Queued USB transfers; 0 = AUTO."),
        setting("CALibration:OUTPut:FREQuency", "device.cal_frequency_hz", Number("Hz", 32, 100e3, name="Hz"), "Wanted frequency of the probe compensation output."),
        query("CALibration:OUTPut:FREQuency:ACTual", lambda s, n, p: encode_cal_frequency(s.instrument.settings.device.cal_frequency_hz)[1], "Frequency that the output really has.", "<Hz>"),
    ),
)  # fmt: skip

_DEMO = Group(
    "Demo device",
    "Error -241 if a real oscilloscope is connected.",
    (
        Command("DEMO:SCENario", "Load signals and a matching set-up, then run.", _load_scenario, None, "<name>", needs=(1, 1)),
        query("DEMO:SCENario:CATalog", lambda s, n, p: ",".join(quote(name) for name in _scenarios()), "All scenarios.", "<string>,..."),
        Command("DEMO:SIGNal<n>", "Connect a signal to a channel, e.g. `:DEMO:SIGNal1 sine,frequency=2kHz,amplitude=1V`.", _demo_signal, _demo_signal_query, "<signal>[,<name>=<value>...]", returns="<JSON>", needs=(1, 20), suffixes=2),
        Command("DEMO:PAIR", "Connect a pair of signals to both channels.", _demo_pair, None, "<signal pair>[,<name>=<value>...]", needs=(1, 20)),
        query("DEMO:CATalog", _demo_catalog, "All signals and pairs with their parameters.", "<JSON>"),
    ),
)  # fmt: skip

_SYSTEM = Group(
    "System",
    "",
    (
        query("SYSTem:ERRor[:NEXT]", lambda s, n, p: s.next_error(), 'Oldest entry of the error queue. Read until it says `0,"No error"`.', '<code>,"<text>"'),
        query("SYSTem:ERRor:COUNt", lambda s, n, p: len(s.errors), "Entries in the error queue.", "<n>"),
        query("SYSTem:VERSion", lambda s, n, p: "1999.0", "Version of the SCPI rules.", "1999.0"),
        query("SYSTem:HELP:HEADers", lambda s, n, p: block(header_list().encode()), "All commands.", "<block with one header per line>"),
        action("SYSTem:PRESet", _reset, "Same as `*RST`."),
        Command("SYSTem:SETTings", "All settings, or a part of them, as JSON, e.g. `'{\"trigger\": {\"level\": 1.5}}'`. What is left out stays as it is; a list of measurements or decoders and the options of a protocol are replaced as a whole. If a name or a value is wrong, nothing is changed and the error queue says what it is.", _all_settings, lambda s, n, p: dump_json(s.instrument.settings).encode(), "<JSON string or block>", returns="<JSON>", needs=(1, 1)),
        Command("SETTing", "Any setting by its path, for what has no command of its own, e.g. `SETTing \"trigger.level\",1.5`. The paths are those of the script API; that of a group takes JSON as above. Without path the query returns everything.", _set_any, _get_any, '"<path>",<value>', '["<path>"]', "<value> or <JSON>", (2, 2), (0, 1)),
        Command("PRESet:LOAD", "Apply a preset.", _load_preset, None, "<name>", needs=(1, 1)),
        Command("PRESet:SAVE", "Store the present settings as a preset; replaces one of the same name.", _save_preset, None, "<name>", needs=(1, 1)),
        query("PRESet:CATalog", _preset_names, "All presets.", "<string>,..."),
    ),
)  # fmt: skip

GROUPS: tuple[Group, ...] = (
    _COMMON, _RUN, _CHANNELS, _TIMEBASE, _TRIGGER, _ACQUIRE, _WAVEFORM, _MEASURE, _MATH, _SPECTRUM, _DECODE,
    _MASK, _CURSOR, _DISPLAY, _REFERENCE, _ANALYSIS, _DEVICE, _DEMO, _SYSTEM,
)  # fmt: skip

#: Usual names of measurements besides the ones in the registry.
MEASUREMENT_ALIASES = {
    "FREQuency": "freq", "PERiod": "period", "RISetime": "rise_time", "FALLtime": "fall_time", "PWIDth": "width_pos",
    "NWIDth": "width_neg", "PDUTy": "duty_pos", "NDUTy": "duty_neg", "OVERshoot": "overshoot_pos",
    "PREShoot": "preshoot_pos", "VAVerage": "vavg", "PHASe": "phase_rr", "DELay": "delay_rr",
}  # fmt: skip


# --------------------------------------------------------------------------------------
# Finding a command
# --------------------------------------------------------------------------------------


def _spellings(header: str) -> set[str]:
    """Every allowed spelling of a header, in capitals.  A numeric suffix is written ``#``."""
    pieces = re.split(r"(\[[^]]*\]|\{[^}]*\})", header)
    variants = [
        ("", p[1:-1]) if p.startswith("[") else p[1:-1].split("|") if p.startswith("{") else (p,)
        for p in pieces
    ]
    result = set()
    for choice in itertools.product(*variants):
        nodes = [node for node in "".join(choice).split(":") if node]
        forms = []
        for node in nodes:
            name, suffixed = node.removesuffix("<n>"), node.endswith("<n>")
            names = {name.upper(), short_form(name)}
            forms.append(names | {f"{x}#" for x in names} if suffixed else names)
        result.update(":".join(spelling) for spelling in itertools.product(*forms))
    return result


@functools.cache
def _table() -> dict[str, Command]:
    table: dict[str, Command] = {}
    for command in all_commands():
        for spelling in _spellings(command.header):
            if spelling in table:
                raise ValueError(f"{spelling} is ambiguous: {table[spelling].header} and {command.header}")
            table[spelling] = command
    for word, kind in [*MEASUREMENT_ALIASES.items(), *((kind.upper(), kind) for kind in MEASUREMENTS)]:
        for spelling in _spellings(f"MEASure:{word}"):
            table.setdefault(spelling, _measurement_command(kind))
    return table


def _measurement_command(kind: str) -> Command:
    def read(s: ScpiSession, n: int, p: list[Param]) -> float:
        return _measure(s, n, [Param(kind), *p])

    return query(f"MEASure:{kind.upper()}", read, MEASUREMENTS[kind].description, "", "", (0, 2))


def all_commands() -> Iterator[Command]:
    for group in GROUPS:
        yield from group.commands


def find_command(header: str) -> tuple[Command, int]:
    """Command for a header without ``?`` and its numeric suffix (default 1).  Raises ScpiError."""
    key = header.upper().lstrip(":")
    command = _table().get(key)
    if command is not None:
        return command, 1
    numbers = re.findall(r"\d+(?=:|$)", key)
    command = _table().get(re.sub(r"\d+(?=:|$)", "#", key, count=1)) if numbers else None
    if command is None:
        raise ScpiError(-113, header)
    n = int(numbers[0])
    if not 1 <= n <= command.suffixes:
        raise ScpiError(-114, f"{header}, allowed: 1 to {command.suffixes}")
    return command, n


@functools.cache
def _kinds() -> dict[str, Kind]:
    """Limits and names of the settings by general path.  ``.*`` stands for every entry of a table."""
    line = Source(empty=True)
    return {c.path: c.kind for c in all_commands() if c.path and c.kind} | {
        "ch{n}.volts_per_div": Number("V", T.VOLTS_PER_DIV[0], T.VOLTS_PER_DIV[-1]),
        "measurements.{i}.kind": _KIND,
        "measurements.{i}.source": Source(),
        "measurements.{i}.source2": Source(empty=True),
        "decoders.{i}.protocol": _PROTOCOL,
        "decoders.{i}.sources.*": line,
        "decoders.{i}.thresholds.*": _LEVEL,
        "trigger.serial.sources.*": line,
        "trigger.serial.thresholds.*": _LEVEL,
        "spectrum.sources.*": Source(),
    }


def _general(path: str) -> str:
    """``ch2.probe`` -> ``ch{n}.probe``, ``math.0.unit`` -> ``math.{i}.unit``"""
    return re.sub(r"\.\d+\.", ".{i}.", re.sub(r"^ch\d\.", "ch{n}.", path))


def _kind_of(path: str) -> Kind | None:
    """Limits and names of the setting ``path``, None if nothing describes them."""
    return _kinds().get(_general(path))


def settings_table() -> list[dict[str, str]]:
    """Path, default and allowed values of every setting, for help texts."""
    rows = []

    def visit(path: str, value: Any) -> None:
        children: Iterable[tuple[Any, Any]] = ()
        if is_dataclass(value):
            children = vars(value).items()
        elif isinstance(value, list) and value and is_dataclass(value[0]):
            children = enumerate(value)
        else:
            shown = value if isinstance(value, str) else json.dumps(value)
            rows.append({"path": path, "default": shown, "allowed": _allowed(_kind_of(path), value)})
        for name, child in children:
            visit(f"{path}.{name}" if path else str(name), child)

    visit("", T.ScopeSettings())
    return rows


def _allowed(kind: Kind | None, default: Any) -> str:
    if isinstance(default, bool) and not isinstance(kind, Words):
        return "on, off"
    if isinstance(kind, Words):
        values = dict.fromkeys(kind.values)
        return ", ".join(json.dumps(v) if isinstance(v, bool) else str(v) or "empty" for v in values)
    if isinstance(kind, (Name, Source)):
        return ", ".join(kind.names)
    if isinstance(kind, Number):
        plain = copy.copy(kind)
        plain.factor, plain.unit = 1.0, "" if kind.factor != 1.0 else kind.unit
        words = "".join(
            f", {value:g} = {word}" for word, value in (kind.words.words if kind.words else {}).items()
        )
        return plain.range_text + words
    if isinstance(default, enum.Enum):
        return ", ".join(type(default))
    if isinstance(kind, Color):
        return "#RRGGBB or empty"
    return {str: "text", list: "JSON list", dict: "JSON object"}.get(type(default), "number")


def header_list() -> str:
    lines = []
    for command in all_commands():
        mark = "" if command.read and command.write else "?/qonly/" if command.read else "/nquery/"
        lines.append((command.header if command.header.startswith("*") else ":" + command.header) + mark)
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Parsing messages
# --------------------------------------------------------------------------------------

_SPECIAL = re.compile(r"[;,\"'#]")


def _after_string(text: str, start: int) -> int:
    """Index behind the string that starts at ``start``; a doubled quote stands for one."""
    mark, i = text[start], start + 1
    while True:
        i = text.find(mark, i)
        if i < 0:
            raise ScpiError(-151, "a quotation mark is missing")
        if text[i : i + 2] != mark * 2:
            return i + 1
        i += 2


def _block_span(text: str, start: int) -> tuple[int, int] | None:
    """Begin and end of the data of the block at ``start``; None if there is no block, but ``#H1F``."""
    digits = text[start + 1 : start + 2]
    if not digits or digits not in "0123456789":
        return None
    if digits == "0":
        return start + 2, len(text)
    begin = start + 2 + int(digits)
    length = text[start + 2 : begin]
    if not (length.isascii() and length.isdigit()) or begin + int(length) > len(text):
        raise ScpiError(-161, "the block is shorter than its header says")
    return begin, begin + int(length)


def _split(text: str, separator: str) -> list[str]:
    """Split at ``separator`` outside strings and blocks."""
    parts, begin, i = [], 0, 0
    while match := _SPECIAL.search(text, i):
        i, mark = match.start(), match[0]
        if mark in "\"'":
            i = _after_string(text, i)
        elif mark == "#":
            span = _block_span(text, i)
            i = span[1] if span else i + 1
        else:
            if mark == separator:
                parts.append(text[begin:i])
                begin = i + 1
            i += 1
    return [*parts, text[begin:]]


def _param(text: str) -> Param:
    """One parameter; ``text`` holds bytes as characters, see :meth:`ScpiSession.execute`."""
    text = text.strip()
    if not text:
        raise ScpiError(-109, "there is nothing between two commas")
    quoted = True
    if text[0] in "\"'":
        if _after_string(text, 0) != len(text):
            raise ScpiError(-102, "unexpected characters behind a string")
        text = text[1:-1].replace(text[0] * 2, text[0])
    elif text[0] == "#" and (span := _block_span(text, 0)):
        text = text[slice(*span)]
    else:
        quoted = False
    return Param(text.encode("latin-1").decode("utf-8", "replace"), quoted)


_HEADER = re.compile(r"\s*([*:]?[A-Za-z_][\w:]*)(\??)(?:\s+|$)")


# --------------------------------------------------------------------------------------
# Session
# --------------------------------------------------------------------------------------


@dataclass
class WaveSelection:
    """What ``WAVeform:DATA?`` sends."""

    source: str = "CH1"
    format: str = "ascii"
    big_endian: bool = False
    part: str = "y"
    range: str = "screen"
    start: int = 1
    stop: int = 0
    points: int = 0


@dataclass
class CodedWave:
    """A part of a trace with the numbers that turn codes into values."""

    y: np.ndarray
    x_increment: float
    x_origin: float
    y_increment: float
    y_origin: float
    y_reference: int
    highest_code: int = field(default=0, repr=False)

    def codes(self, dtype: np.dtype) -> np.ndarray:
        """0 for missing samples, else 1 ... highest code."""
        with np.errstate(invalid="ignore"):
            codes = np.rint((self.y.astype(np.float64) - self.y_origin) / self.y_increment) + self.y_reference
        codes = np.clip(codes, 1, self.highest_code)
        return np.where(np.isfinite(codes), codes, 0).astype(dtype)


class ScpiSession:
    """Executes SCPI messages for one client."""

    QUEUE_LENGTH = 32

    def __init__(
        self,
        instrument: Instrument,
        screenshot: Callable[[], bytes] | None = None,
        *,
        lock: threading.RLock | None = None,
        cancelled: Callable[[], bool] = lambda: False,
        interrupted: Callable[[float], bool] = lambda since: False,
    ) -> None:
        """``lock`` makes changes of lists safe between sessions.

        Both functions end ``*OPC?`` and ``*WAI``: ``cancelled()`` when the client has gone, and
        ``interrupted(since)`` when it does not want to wait any longer, which it does since the time
        ``since`` (:func:`time.monotonic`).
        """
        self.instrument = instrument
        self.completion = Completion(instrument)
        self.lock = lock or threading.RLock()
        self.errors: deque[tuple[int, str]] = deque()
        self.events = 128  # power on
        self.event_mask = 0
        self.service_mask = 0
        self.wave = WaveSelection()
        self._screenshot = screenshot
        self._cancelled = cancelled
        self._interrupted = interrupted
        self._opc_requested = False
        self._unsubscribe = instrument.subscribe("error", self._device_error)

    def close(self) -> None:
        self._unsubscribe()
        self.completion.close()

    # -- executing ---------------------------------------------------------------------

    def execute(self, message: str | bytes) -> bytes:
        """Run one program message and return the answers without line end, b"" if there are none.

        Never raises; mistakes go to the error queue and the remaining commands are executed.
        """
        # Block lengths count bytes, so the message is handled as one character per byte.
        raw = message.encode() if isinstance(message, str) else message
        answers: list[bytes] = []
        try:
            units = _split(raw.decode("latin-1"), ";")
        except ScpiError as error:
            self.add_error(error)
            return b""
        path = ""
        for unit in units:
            if not unit.strip():
                continue
            try:
                path, answer = self._execute_unit(unit, path)
                if answer is not None:
                    answers.append(answer)
            except ScpiError as error:
                self.add_error(error)
            except Exception as error:
                self.add_error(self._translate(error))
        return b";".join(answers)

    def _execute_unit(self, unit: str, path: str) -> tuple[str, bytes | None]:
        match = _HEADER.match(unit)
        if match is None:
            raise ScpiError(-102, unit.strip()[:60])
        header, is_query, rest = match[1], bool(match[2]), unit[match.end() :]
        command, n, path = self._resolve(header, path)
        handler = command.read if is_query else command.write
        if handler is None:
            raise ScpiError(-113, f"{header} is {'not a query' if is_query else 'a query only'}")
        params = [_param(p) for p in _split(rest, ",")] if rest.strip() else []
        fewest, most = command.query_needs if is_query else command.needs
        if len(params) < fewest:
            raise ScpiError(-109, header)
        if len(params) > most:
            raise ScpiError(-108, header)
        value = handler(self, n, params)
        return path, self._format(value) if is_query else None

    @staticmethod
    def _resolve(header: str, path: str) -> tuple[Command, int, str]:
        """Find the command; ``path`` is where the previous one of the message left off."""
        if header.startswith("*"):
            return *find_command(header), path
        parent = header.lstrip(":").rpartition(":")[0]
        if path and not header.startswith(":"):
            with contextlib.suppress(ScpiError):
                command, n = find_command(f"{path}:{header}")
                return command, n, f"{path}:{parent}" if parent else path
        return *find_command(header), parent

    @staticmethod
    def _format(value: Any) -> bytes:
        if isinstance(value, bytes):
            return value
        if isinstance(value, (bool, np.bool_)):
            return b"1" if value else b"0"
        if isinstance(value, (int, np.integer)):
            return str(int(value)).encode()
        if isinstance(value, (float, np.floating)):
            return format_number(value).encode()
        return str(value).encode()

    @staticmethod
    def _translate(error: Exception) -> ScpiError:
        """The entry of the error queue for an exception from the instrument."""
        text = str(error.args[0]) if isinstance(error, KeyError) and error.args else str(error)
        if isinstance(error, DeviceNotFound):
            return ScpiError(-241, text)
        if isinstance(error, DeviceError):
            return ScpiError(-300, text)
        if isinstance(error, (KeyError, ValueError)):
            return ScpiError(-224, text)
        if isinstance(error, (FileError, TimeoutError)):
            return ScpiError(-200, text)
        log.exception("a SCPI command failed", exc_info=error)
        return ScpiError(-310, f"{type(error).__name__}: {text}")

    # -- status ------------------------------------------------------------------------

    def add_error(self, error: ScpiError) -> None:
        self.events |= error.status_bit
        if len(self.errors) >= self.QUEUE_LENGTH:
            self.errors[-1] = (-350, ERRORS[-350])
        else:
            self.errors.append((error.code, str(error)[:255]))

    def _device_error(self, error: Exception) -> None:
        self.add_error(ScpiError(-300, str(error)))

    def next_error(self) -> str:
        code, text = self.errors.popleft() if self.errors else (0, ERRORS[0])
        return f"{code},{quote(text)}"

    def clear_status(self) -> None:
        self.errors.clear()
        self.events = 0
        self._opc_requested = False

    def request_opc(self) -> None:
        self._opc_requested = True

    def _check_opc(self) -> None:
        if self._opc_requested and not self.completion.busy:
            self._opc_requested = False
            self.events |= 1

    def wait_complete(self) -> int:
        since = time.monotonic()
        if self.completion.wait(cancelled=lambda: self._cancelled() or self._interrupted(since)):
            return 1
        if self._cancelled():
            raise ScpiError(-200, "the connection ended before the acquisition")
        raise ScpiError(-410, "another message came while the acquisition was still waited for")

    def read_events(self) -> int:
        self._check_opc()
        events, self.events = self.events, 0
        return events

    def set_mask(self, name: str, p: list[Param]) -> None:
        setattr(self, name, Integer(0, 255).parse(p[0]))

    @property
    def status_byte(self) -> int:
        self._check_opc()
        status = (4 if self.errors else 0) | (32 if self.events & self.event_mask else 0)
        return status | (64 if status & self.service_mask & ~64 else 0)

    @property
    def operation_condition(self) -> int:
        running, state = self.instrument.running, self.instrument.state
        return (8 if running else 0) | (32 if state is T.RunState.ARMED else 0)

    # -- access for the handlers -------------------------------------------------------

    def update(self, changes: dict[str, Any]) -> None:
        self.instrument.update_many(changes)

    @property
    def demo(self) -> Any:
        device = self.instrument.device
        if not hasattr(device, "set_signal"):
            raise ScpiError(-241, "demo signals need the demo device")
        return device

    def settle(self) -> None:
        self.completion.settle(self._cancelled)

    def result(self) -> AnalysisResult:
        self.settle()
        if self.instrument.last is None:
            raise ScpiError(-230, "there is no record yet, use SINGle or RUN first")
        return self.instrument.last

    def trace(self, key: str) -> T.Trace:
        trace = self.result().frame.traces.get(key)
        if trace is None or not len(trace.y):
            raise ScpiError(-230, f"there is no waveform of {key}, is it switched on?")
        return trace

    def decoder(self, n: int) -> T.DecoderSettings:
        decoders = self.instrument.settings.decoders
        if n > len(decoders):
            raise ScpiError(-221, f"there is no decoder {n}, add it with DECode{n}:PROTocol")
        return decoders[n - 1]

    def screenshot_block(self) -> bytes:
        if self._screenshot is None:
            raise ScpiError(-200, "screenshots need the program window")
        return block(self._screenshot())

    # -- waveforms ---------------------------------------------------------------------

    def reset_waveform(self) -> None:
        self.wave = WaveSelection()

    def coded_wave(self) -> CodedWave:
        """The selected samples.  Their scale depends on the whole range, not on start and stop."""
        trace, wave = self.trace(self.wave.source), self.wave
        if wave.range == "screen":
            trace = screen_part(trace, self.instrument)
        y = getattr(trace, wave.part)
        if y is None:
            raise ScpiError(-230, f"{wave.source} has no envelope, use peak detect or envelope mode")
        first, last = wave.start - 1, wave.stop or len(y)
        part = y[first:last]
        if not len(part):
            raise ScpiError(-222, f"there are {len(y)} samples")
        step = math.ceil(len(part) / wave.points) if wave.points else 1
        highest = 255 if wave.format == "byte" else 65535
        increment, origin = _code_scale(y, trace.lsb, highest)
        return CodedWave(
            part[::step],
            trace.dt * step,
            trace.t0 + first * trace.dt,
            increment,
            origin,
            1,
            highest,
        )

    def preamble(self) -> str:
        wave, data = self.wave, self.coded_wave()
        formats = {"byte": 0, "word": 1, "real": 2, "ascii": 4}
        parts = {"y": 0, "y_min": 1, "y_max": 2}
        numbers = (
            formats[wave.format], parts[wave.part], len(data.y), self.result().frame.averages, data.x_increment,
            data.x_origin, 0, data.y_increment, data.y_origin, data.y_reference,
        )  # fmt: skip
        return ",".join(map(format_number, numbers))

    def waveform_data(self) -> bytes:
        data = self.coded_wave()
        order = ">" if self.wave.big_endian else "<"
        if self.wave.format == "byte":
            return block(data.codes(np.dtype("u1")).tobytes())
        if self.wave.format == "word":
            return block(data.codes(np.dtype(f"{order}u2")).tobytes())
        return self.encode_values(data.y)

    def encode_values(self, values: np.ndarray) -> bytes:
        """Values as text, or as 32-bit floats for all binary formats."""
        if self.wave.format != "ascii":
            order = ">" if self.wave.big_endian else "<"
            return block(np.asarray(values).astype(f"{order}f4").tobytes())
        text = ",".join(["%.7G"] * len(values)) % tuple(np.asarray(values, np.float64).tolist())
        return text.replace("NAN", NOT_A_NUMBER).replace("INF", "9.9E37").encode()


def _code_scale(y: np.ndarray, lsb: float, highest: int) -> tuple[float, float]:
    """Units per code and the value of code 1.  Uses the ADC step if all codes fit."""
    finite = y[np.isfinite(y)]
    if not len(finite):
        return 1.0, 0.0
    low, high = float(finite.min()), float(finite.max())
    span = high - low
    if highest == 255 and lsb > 0 and span <= lsb * (highest - 1) * 1.000001:
        return lsb, low
    return (span / (highest - 1) or 1.0), low


# --------------------------------------------------------------------------------------
# Server
# --------------------------------------------------------------------------------------

_FRAMING = re.compile(rb"\n|\"[^\"\n]*\"|'[^'\n]*'|#[1-9]")
_HTTP = re.compile(rb"(GET|POST|HEAD|PUT|OPTIONS|CONNECT|DELETE|PATCH) \S+ HTTP/", re.IGNORECASE)


class MessageReader:
    """Cuts the byte stream into messages.  A line feed inside a block does not end one."""

    def __init__(self, longest: int = MAX_MESSAGE) -> None:
        self.longest = longest
        self._buffer = bytearray()
        self._discard = False

    def feed(self, data: bytes) -> Iterator[bytes | None]:
        """Complete messages without line end; None for one that was too long."""
        self._buffer += data
        while True:
            end = self._buffer.find(b"\n") if self._discard else self._find_end()
            if end >= 0:
                message = bytes(self._buffer[:end]).rstrip(b"\r")
                del self._buffer[: end + 1]
                if not self._discard:
                    yield message
                self._discard = False
                continue
            if self._discard:
                self._buffer.clear()
            elif len(self._buffer) > self.longest + 1024:  # room for the command around a longest block
                self._buffer.clear()
                self._discard = True
                yield None
            return

    def _find_end(self) -> int:
        """Position of the line feed that ends the first message, -1 if it has not arrived."""
        i = 0
        while match := _FRAMING.search(self._buffer, i):
            if match[0] == b"\n":
                return match.start()
            i = match.end()
            if match[0].startswith(b"#"):
                digits = bytes(self._buffer[i : i + int(match[0][1:])])
                if len(digits) < int(match[0][1:]) and b"\n" not in digits:
                    return -1
                if digits.isdigit() and int(digits) <= self.longest:
                    i += len(digits) + int(digits)
                    if i > len(self._buffer):
                        return -1
        return -1


class ScpiServer:
    """Serves SCPI on a TCP port.  Off until :meth:`start` is called.

    There is no password, so anybody who can reach the port controls the scope.  Listen on another address
    than the local one only in networks you trust.  ``screenshot()`` returns a PNG file; it is called on a
    thread of the server.
    """

    MAX_CLIENTS = 8
    #: A client that sends nothing more may still wait for its answer, as in ``echo "*IDN?" | nc -N ...``.
    LINGER_S = 10.0

    def __init__(
        self,
        instrument: Instrument,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        screenshot: Callable[[], bytes] | None = None,
    ) -> None:
        self._instrument = instrument
        self._host, self._port = host, port
        self._screenshot = screenshot
        self._lock = threading.RLock()
        self._list_lock = threading.RLock()  # for read-modify-write of settings by several clients
        self._listener: socket.socket | None = None
        self._connections: dict[socket.socket, str] = {}
        self._threads: set[threading.Thread] = set()
        self._closing = threading.Event()

    @property
    def running(self) -> bool:
        return self._listener is not None

    @property
    def address(self) -> tuple[str, int] | None:
        """Host and port while the server runs.  Port 0 in the constructor picks a free one."""
        listener = self._listener
        return listener.getsockname()[:2] if listener is not None else None

    @property
    def clients(self) -> tuple[str, ...]:
        """Addresses of the connected clients, e.g. ``("127.0.0.1:50312",)``."""
        with self._lock:
            return tuple(self._connections.values())

    def start(self) -> tuple[str, int]:
        """Begin to listen and return the address.  Raises OSError if the port is not available."""
        with self._lock:
            if self._listener is not None:
                return self._listener.getsockname()[:2]
            family = socket.AF_INET6 if ":" in self._host else socket.AF_INET
            listener = socket.socket(family, socket.SOCK_STREAM)
            try:
                # On Windows SO_REUSEADDR would let another program take over the port.
                option = getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR)
                listener.setsockopt(socket.SOL_SOCKET, option, 1)
                listener.bind((self._host, self._port))
                listener.listen(self.MAX_CLIENTS)
                listener.settimeout(0.5)  # closing a socket does not wake accept() everywhere
            except OSError:
                listener.close()
                raise
            self._closing.clear()
            self._listener = listener
            self._spawn(self._accept, listener)
            address = listener.getsockname()[:2]
        log.info("SCPI server listens on %s port %d", *address)
        return address

    def stop(self) -> None:
        """Close the port and all connections."""
        self._closing.set()
        with self._lock:
            listener, self._listener = self._listener, None
            connections, threads = list(self._connections), list(self._threads)
        for connection in (listener, *connections):
            if connection is not None:
                _shut(connection)
        for thread in threads:
            if thread is not threading.current_thread():
                thread.join(2.0)

    def _spawn(self, target: Callable[..., None], *args: Any) -> None:
        def body() -> None:
            try:
                target(*args)
            finally:
                with self._lock:
                    self._threads.discard(threading.current_thread())

        thread = threading.Thread(target=body, name="scpi", daemon=True)
        with self._lock:
            self._threads.add(thread)
        thread.start()

    def _accept(self, listener: socket.socket) -> None:
        while not self._closing.is_set():
            try:
                connection, peer = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                if self._closing.is_set():
                    return
                log.warning("accepting a connection failed", exc_info=True)
                time.sleep(0.1)
                continue
            with self._lock:
                full = len(self._connections) >= self.MAX_CLIENTS
                if not full:
                    self._connections[connection] = f"{peer[0]}:{peer[1]}"
            if full:
                log.warning("SCPI: too many connections, %s refused", peer[0])
                _shut(connection)
            else:
                self._spawn(self._serve, connection)

    def _serve(self, connection: socket.socket) -> None:
        connection.settimeout(None)
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        inbox = _Inbox(connection)
        session = ScpiSession(
            self._instrument,
            self._screenshot,
            lock=self._list_lock,
            cancelled=lambda: self._closing.is_set() or inbox.silence() > self.LINGER_S,
            interrupted=inbox.is_overtaken,
        )
        try:
            while not self._closing.is_set() and inbox.fetch():
                message = inbox.current.text
                if message is None:
                    session.add_error(ScpiError(-363, f"more than {MAX_MESSAGE} bytes without line feed"))
                    continue
                if _HTTP.match(message):
                    # A web page tries to reach local services through the user's browser.
                    log.warning("SCPI: closed a connection that speaks HTTP")
                    return
                answer = session.execute(message)
                if answer and not inbox.current.abandoned:
                    connection.sendall(answer + b"\n")
        except OSError as error:
            log.debug("SCPI connection ended: %s", error)
        finally:
            session.close()
            with self._lock:
                self._connections.pop(connection, None)
            _shut(connection)


@dataclass
class _Message:
    text: bytes | None  # None for one that was too long
    arrival: float
    abandoned: bool = False  # the client has gone on without waiting for the answer

    @property
    def headers(self) -> list[str]:
        """Headers of the commands, with ``?`` for queries."""
        try:
            units = _split((self.text or b"").decode("latin-1"), ";")
        except ScpiError:
            return []
        return [match[1] + match[2] for match in map(_HEADER.match, units) if match]

    @property
    def is_query(self) -> bool:
        return any(header.endswith("?") for header in self.headers)

    @property
    def is_urgent(self) -> bool:
        """Does it end an acquisition or begin a new conversation?"""
        return any(header.lstrip(":").upper() in _urgent_headers() for header in self.headers)


@functools.cache
def _urgent_headers() -> frozenset[str]:
    commands = ("*CLS", "*RST", "*TRG", "STOP", "SYSTem:PRESet", "{FORCe|TFORce|TRIGger:FORCe}")
    return frozenset(spelling for header in commands for spelling in _spellings(header))


class _Inbox:
    """The messages of one client.  They are also received while an earlier one is being executed.

    Programs may send several messages without waiting for answers, and expect all of them to be executed
    in order.  But a program that has asked something and sends the next message much later has given up
    waiting for the answer, so ``*OPC?`` must not keep it from being heard.
    """

    #: Seconds after which a message has not been sent together with the one that is being executed.
    TOGETHER_S = 0.5
    #: Bytes to keep for a client that sends faster than its messages can be executed.
    LONGEST = 4 * MAX_MESSAGE

    def __init__(self, connection: socket.socket) -> None:
        self._connection = connection
        self._reader = MessageReader()
        self._waiting: deque[_Message] = deque()
        self._size = 0  # bytes in it
        self._ended_at = math.inf  # when the client has said that it will send nothing more
        self.current = _Message(b"", 0.0)

    def fetch(self) -> bool:
        """Wait for the next message and make it the current one.  False if there will be none."""
        while not self._waiting:
            if self._ended_at < math.inf:
                return False
            self._receive()
        self.current = self._waiting.popleft()
        self._size -= len(self.current.text or b"")
        return True

    def _receive(self) -> None:
        data = self._connection.recv(65536)
        now = time.monotonic()
        if not data:
            self._ended_at = now
        for text in self._reader.feed(data):
            self._waiting.append(_Message(text, now))
            self._size += len(text or b"")

    def _poll(self) -> None:
        """Take what has arrived, without waiting."""
        with contextlib.suppress(OSError, ValueError):
            while (
                self._ended_at == math.inf
                and self._size < self.LONGEST
                and select.select([self._connection], [], [], 0)[0]
            ):
                self._receive()
            return
        self._ended_at = min(self._ended_at, time.monotonic())  # the connection is broken

    def silence(self) -> float:
        """Seconds since the client has closed its side of the connection, 0 while it is open."""
        self._poll()
        return max(0.0, time.monotonic() - self._ended_at)

    def is_overtaken(self, since: float) -> bool:
        """Has the client gone on while the current message has been waiting since ``since``?

        Then nobody will read the answer to it, nor to what was sent before the new message.
        """
        self._poll()
        if self.current.abandoned:
            return True
        expected = self.current.is_query
        for number, message in enumerate(self._waiting):
            if message.arrival - since > self.TOGETHER_S and (expected or message.is_urgent):
                for earlier in (self.current, *itertools.islice(self._waiting, number)):
                    earlier.abandoned = True
                return True
            expected = expected or message.is_query
        return False


def _shut(connection: socket.socket) -> None:
    with contextlib.suppress(OSError):
        connection.shutdown(socket.SHUT_RDWR)
    connection.close()


# --------------------------------------------------------------------------------------
# Documentation
# --------------------------------------------------------------------------------------

_INTRODUCTION = f"""\
# Remote control with SCPI

<!-- Generated from src/scopestudio/automation/scpi.py. Do not edit; run: python -m scopestudio.automation.scpi > docs/SCPI.md -->

{APP_NAME} understands SCPI commands on a TCP socket, like bench oscilloscopes with a LAN port do. Any language that can
open a socket can control it. The server is **off** until it is switched on in the preferences, or started without a
window:

```
scopestudio-cli scpi --demo
```

(In the installed Windows program the command line tool is `ScopeStudio6022-cli.exe` in the program folder.)

It listens on **{DEFAULT_HOST}**, port **{DEFAULT_PORT}**, so only programs on the same computer can connect. There is no password:
if you make it listen on another address, everybody in that network can control the scope. SCPI commands cannot start
programs and cannot read or write files other than presets. Up to {ScpiServer.MAX_CLIENTS} clients can be connected.

VISA address for PyVISA, LabVIEW and MATLAB: `TCPIP0::127.0.0.1::{DEFAULT_PORT}::SOCKET` with line feed (`\\n`) as termination
character for reading and writing.

```python
import pyvisa
scope = pyvisa.ResourceManager().open_resource(
    "TCPIP0::127.0.0.1::{DEFAULT_PORT}::SOCKET", read_termination="\\n", write_termination="\\n"
)
print(scope.query("*IDN?"))
scope.write(":CHANnel1:SCALe 0.5;:TIMebase:SCALe 200us;:TRIGger:LEVel 0.1")
scope.query(":SINGle;*OPC?")
print(scope.query_ascii_values(":MEASure:FREQuency? CH1;VPP? CH1", separator=";"))
```

More examples are in the folder `examples`: `bode_scpi.py` (plain sockets) and `pyvisa_capture.py`.

## Rules

* A message is one line, ended by a line feed. It may hold several commands separated by `;`.
* Commands can be written in the short form (capital letters) or in the long form, in any case: `:CHAN1:SCAL`,
  `:channel1:scale`. Parts in `[ ]` may be left out, of `{{A|B}}` one is written. `<n>` is a number, 1 if left out.
* After `;` a command without leading `:` continues on the level of the previous one: `:CHAN1:SCAL 1;POS 2`.
* A query ends with `?`. The answers to several queries in one message come in one line, separated by `;`.
* Numbers may have a unit with SI prefix: `500mV`, `10 us`, `2.5kHz`. Case does not count, so `M` is milli, but mega for
  hertz, samples and ohms (`1MHz`, `10MSa/s`). `#HFF`, `#Q17` and `#B101` are whole numbers.
* `MIN`, `MAX` and `DEF` stand for the limits and the default of a number: `:TIM:SCAL MIN`, `:TIM:SCAL? MAX`.
* Strings are written in `"` or `'`; the same mark inside a string is doubled. Long texts can also be sent as a block
  (`#`, number of digits, number of bytes, bytes). Answers marked JSON are one line of JSON text.
* Mistakes give no answer but an entry in the error queue. A query that fails sends nothing, so your program runs into
  its timeout: ask `:SYSTem:ERRor?` then. This also happens when there is no record yet: send `:RUN` or `:SINGle;*OPC?`
  before you measure.
* The scope runs on while commands are executed. After `:RUN` or a change of settings, queries wait for the next record,
  but no longer than a second, or, while stopped, until the record has been computed again.
* `:SINGle;*OPC?` waits until a trigger has come and the record is analysed, however long that takes, also in the trigger
  mode AUTO. If none may come, give your program a timeout. When it is over, send the next command: it ends the waiting,
  `*OPC?` is not answered any more, and the error queue holds -410. The scope still waits for its trigger; `:FORCe` takes
  a record without one, `:STOP` gives up. Or ask `:TRIGger:STATus?` from time to time instead of `*OPC?`.
* Messages sent in one go are executed one after the other, and no answer is lost. Only a message that comes more than
  {_Inbox.TOGETHER_S:g} s after the waiting has begun ends it. `*WAI` holds the following commands back until then; `:STOP`, `:FORCe`,
  `*TRG`, `*CLS` and `*RST` get through.
"""

_EXAMPLE = """\
## Example with a plain socket

```python
import socket
import struct

with socket.create_connection(("127.0.0.1", 5025), timeout=10) as connection:
    stream = connection.makefile("rwb")

    def write(text):
        stream.write(text.encode() + b"\\n")
        stream.flush()

    def ask(text):
        write(text)
        return stream.readline().decode().strip()

    print(ask("*IDN?"))
    write(":CHAN1:SCAL 0.5;:TIM:SCAL 200us")
    ask(":SING;*OPC?")
    print("Frequency:", float(ask(":MEAS:FREQ? CH1")))

    write(":WAV:SOUR CH1;FORM REAL;DATA?")
    stream.read(2)                       # "#9"
    data = stream.read(int(stream.read(9)))
    stream.read(1)                       # line feed
    volts = struct.unpack(f"<{len(data) // 4}f", data)
    print(len(volts), "samples, error queue:", ask(":SYST:ERR?"))
```
"""


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _document_command(command: Command) -> str:
    header = command.header if command.header.startswith("*") else ":" + command.header
    lines = []
    if command.write is not None:
        lines.append(f"`{header}{' ' + command.parameters if command.parameters else ''}`")
    if command.read is not None:
        lines.append(f"`{header}?{' ' + command.query if command.query else ''}`")
    text = command.help
    if isinstance(command.kind, Number) and command.kind.range_text:
        text += f" Range: {command.kind.range_text}."
    returns = f"`{command.returns}`" if command.returns else ""
    return f"| {'<br>'.join(_cell(x) for x in lines)} | {_cell(returns)} | {_cell(text)} |"


def _document_group(group: Group) -> str:
    rows = ["| Command | Answer | Meaning |", "|---|---|---|", *map(_document_command, group.commands)]
    intro = f"{group.intro}\n\n" if group.intro else ""
    return f"## {group.title}\n\n{intro}" + "\n".join(rows) + "\n"


def _document_measurements() -> str:
    names = {kind: word for word, kind in MEASUREMENT_ALIASES.items()}
    rows = ["| Kind | Also | Unit | Meaning |", "|---|---|---|---|"]
    for kind, d in MEASUREMENTS.items():
        also = f"`{names[kind]}`" if kind in names else ""
        rows.append(f"| `{kind.upper()}` | {also} | {d.unit} | {_cell(d.label)}: {_cell(d.description)} |")
    note = (
        "`:MEASure:<kind>? [<source>[,<source2>]]`. The source is CH1 unless given. Two-channel measurements compare "
        "it with `<source2>`, or with the other channel."
    )
    return f"## Kinds of measurements\n\n{note}\n\n" + "\n".join(rows) + "\n"


def _document_protocols() -> str:
    rows = ["| Protocol | Lines | Options (default) | Trigger events |", "|---|---|---|---|"]
    for key, decoder in sorted(DECODERS.items()):
        lines = ", ".join(
            f"`{line.key}`" + (" (optional)" if line.optional else "") for line in decoder.lines
        )
        options = ", ".join(_document_option(option) for option in decoder.options)
        events = ", ".join(f"`{event}`" for event in decoder.trigger_events)
        rows.append(f"| `{key}` {_cell(decoder.name)} | {lines} | {options} | {events} |")
    return "## Protocols\n\n" + "\n".join(rows) + "\n"


def _document_option(option: Option) -> str:
    choices = f": {_cell(', '.join(map(str, option.choices)))}" if option.choices else ""
    return f"`{option.key}` ({_cell(str(option.default)) or 'empty'}{choices})"


def _document_errors() -> str:
    rows = [f"| {code} | {text} |" for code, text in ERRORS.items()]
    return "## Errors\n\n| Code | Meaning |\n|---|---|\n" + "\n".join(rows) + "\n"


def generate_documentation() -> str:
    """The content of ``docs/SCPI.md``."""
    parts = [
        _INTRODUCTION,
        *map(_document_group, GROUPS),
        _document_measurements(),
        _document_protocols(),
        _document_errors(),
        _EXAMPLE,
    ]
    return "\n".join(parts)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")  # type: ignore[union-attr]
    sys.stdout.write(generate_documentation())
