# SPDX-License-Identifier: GPL-3.0-or-later
"""How long the messages of the serial protocols last.

The live trigger decodes the stream piece by piece.  A piece must hold every message completely,
together with the pause that ends it, or the trigger would miss long ones.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from ..core.types import SerialTriggerSettings

#: No message is waited for longer than this, whatever the options say.
LONGEST = 5.0

#: Protocols with a fixed speed, and those without a speed setting at the lowest usual one.
_SECONDS = {
    "i2c": 0.025,  # 256 bytes at 100 kbit/s
    "spi": 0.025,
    "onewire": 0.025,  # reset, ROM code, command and scratchpad
    "midi": 0.02,  # 60 bytes of a system exclusive message
    "dmx512": 0.03,  # break and 513 slots of 44 us
    "i2s": 0.005,
    "ws2812": 0.015,  # 500 LEDs
    "pwm": 0.05,  # two periods of a servo signal
    "dcc": 0.02,
    "ps2": 0.02,
}
_OTHERS = 0.025


def message_seconds(serial: SerialTriggerSettings, screen: float = math.inf) -> float:
    """Longest message of the chosen protocol including the pause after it, in seconds.

    An automatic speed counts as the lowest one that is common, but one bit should not be
    longer than ``screen`` seconds: fast signals are looked at with fast timebases.
    """

    options = serial.options if isinstance(serial.options, Mapping) else {}

    def option(key: str, default: float) -> float:
        return _positive(options.get(key), default)

    protocol, event = serial.protocol, serial.event
    if protocol == "uart":
        # Automatic recognition of the characters needs some of them, a packet may have many.
        known = option("baud", 0.0)
        characters = 256 if event == "packet" and known else 20
        seconds = characters * (3.0 + option("data_bits", 8.0)) / (known or max(2400.0, 1.0 / screen))
    elif protocol == "modbus":
        seconds = 260 * 11 / option("baud", max(9600.0, 1.0 / screen))
    elif protocol == "lin":
        seconds = 180 / option("baud", 2400.0)
    elif protocol == "can":
        seconds = 700 / option("bitrate", 35_000.0)  # CAN FD with 64 bytes
    elif protocol == "manchester":
        seconds = 256 / option("bitrate", 5000.0)
    elif protocol == "sent":
        # A message in the slow channel takes up to 18 frames.
        seconds = (18 if event == "serial" else 3) * 350e-6 * option("tick_us", 10.0)
    elif protocol == "ir_nec":
        seconds = 0.12 * option("unit_us", 562.5) / 562.5
    elif protocol == "ir_rc5":
        seconds = 0.045 * option("half_bit_us", 889.0) / 889.0
    elif protocol == "dali":
        # Some commands are only valid if they are repeated within 100 ms.
        seconds = 0.16 if event == "error" else 0.04 * option("half_bit_us", 416.7) / 416.7
    elif protocol == "quadrature":
        seconds = 0.01 + 1.2e-3 * option("pause_ms", 100.0)
    elif protocol == "parallel2":
        seconds = _OTHERS + 1e-6 * option("min_us", 0.0)
    else:
        seconds = _SECONDS.get(protocol, _OTHERS)
    return min(seconds, LONGEST)


def _positive(value: Any, default: float) -> float:
    """``value`` as a number, ``default`` if it is none or not above zero (automatic)."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) and number > 0 else default
