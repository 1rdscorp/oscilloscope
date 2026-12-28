#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Frequency response over the SCPI server, with nothing but Python's own ``socket``.

Channel 1 measures the input of the circuit, channel 2 its output.  Start the server first, in the preferences
of the program or with

    scopestudio-cli scpi --demo

With the demo device the script also is the signal generator.  With a real scope, change ``set_generator()`` so
that it controls yours, or let it ask you to turn the knob, which is what it does now.
"""

import argparse
import csv
import socket


class Scope:
    """A SCPI connection: one line out, one line back."""

    def __init__(self, host: str, port: int) -> None:
        self._socket = socket.create_connection((host, port), timeout=15)
        self._stream = self._socket.makefile("rw", encoding="utf-8", newline="\n")

    def write(self, command: str) -> None:
        self._stream.write(command + "\n")
        self._stream.flush()

    def ask(self, command: str) -> str:
        self.write(command)
        return self._stream.readline().strip()

    def check(self) -> None:
        """Stop with a message if one of the commands was wrong."""
        code, _, text = self.ask(":SYSTem:ERRor?").partition(",")
        if code != "0":
            raise SystemExit(f"The scope reports {code}: {text}")


def set_generator(scope: Scope, demo: bool, frequency: float, corner: float) -> None:
    if demo:
        scope.write(f":DEMO:PAIR filter,frequency={frequency},corner={corner}")
    else:
        input(f"Set your generator to {frequency:.6g} Hz and press Enter. ")


def frequencies(start: float, stop: float, points: int) -> list[float]:
    ratio = (stop / start) ** (1 / max(1, points - 1))
    return [start * ratio**k for k in range(points)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5025)
    parser.add_argument("--start", type=float, default=100, help="first frequency in Hz")
    parser.add_argument("--stop", type=float, default=10_000, help="last frequency in Hz")
    parser.add_argument("--points", type=int, default=13)
    parser.add_argument(
        "--corner", type=float, default=1000, help="corner frequency of the demo filter in Hz"
    )
    parser.add_argument("--csv", help="also write the result to this file")
    args = parser.parse_args()

    scope = Scope(args.host, args.port)
    print(scope.ask("*IDN?"))
    demo = '"is_demo": true' in scope.ask(":DEVice:INFO?")
    scope.write(":CHANnel1 ON;:CHANnel2 ON;:CHANnel1:SCALe 1;:CHANnel2:SCALe 1")
    scope.write(":TRIGger:TYPE EDGE;SOURce CH1;LEVel 0")
    scope.check()

    rows = []
    print(f"{'frequency':>12} {'gain':>9} {'phase':>8}")
    for frequency in frequencies(args.start, args.stop, args.points):
        set_generator(scope, demo, frequency, args.corner)
        scope.write(f":TIMebase:SCALe {1 / frequency:.6g}")  # ten periods on the screen
        scope.ask(":SINGle;*OPC?")
        row = [float(x) for x in scope.ask(f":BODE:MEASure? {frequency:.9g}").split(",")]
        scope.check()
        rows.append(row)
        print(f"{row[0]:9.1f} Hz {row[1]:6.2f} dB {row[2]:6.1f} °")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerows([["frequency_hz", "gain_db", "phase_deg"], *rows])
        print("Saved", args.csv)


if __name__ == "__main__":
    main()
