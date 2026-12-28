# SPDX-License-Identifier: GPL-3.0-or-later
"""Command line of the graphical program: ``scopestudio [options] [file]``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from scopestudio import APP_NAME, __version__

THEMES = ("dark", "light", "contrast", "print")


class _Parser(argparse.ArgumentParser):
    """Shows help and mistakes in a window if the program has no console."""

    def _print_message(self, message: str, file: object = None) -> None:
        if not message:
            return
        if sys.stdout is not None or sys.stderr is not None:
            super()._print_message(message, file or sys.stderr or sys.stdout)
        elif sys.platform == "win32":
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, message, APP_NAME, 0x40)


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="scopestudio",
        description="Oscilloscope for the Hantek 6022BE.",
        epilog="Damaged settings? Start with --safe-mode to look, or with --reset to begin again.",
    )
    add = parser.add_argument
    add("file", nargs="?", type=Path, help="session or waveform file to open")
    add("--demo", nargs="?", const="", metavar="SCENARIO",
        help='start with simulated signals, e.g. --demo "I2C sensor"')  # fmt: skip
    add("--theme", choices=THEMES, help="colours of the program")
    add("--safe-mode", action="store_true", help="neither read nor write the saved settings and layout")
    add("--reset", action="store_true", help="put saved settings, preferences and layout aside")
    add("--log-level", default="info", type=str.lower, choices=("debug", "info", "warning", "error"),
        help="how much goes to the log file")  # fmt: skip
    add(
        "--self-test",
        metavar="FILE",
        type=Path,
        help="test the installation, write a report to FILE and exit",
    )
    add("--version", action="version", version=f"{APP_NAME} {__version__}")
    return parser


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.demo and args.file is None:
        _check_scenario(parser, args)
    return args


def _check_scenario(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """``--demo FILE`` means a demo and a file; anything else has to be the name of a scenario."""
    from scopestudio.device.demo import SCENARIOS

    names = {name.lower(): name for name in SCENARIOS}
    if args.demo.lower() in names:
        args.demo = names[args.demo.lower()]
    elif Path(args.demo).is_file():
        args.file, args.demo = Path(args.demo), ""
    else:
        parser.error(f"there is no demo signal {args.demo!r}; choose from: {', '.join(SCENARIOS)}")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_arguments(argv)
    if args.self_test is not None:
        from scopestudio import selftest

        return int(selftest.run(args.self_test) or 0)
    from scopestudio.ui import app

    return app.run(args)


if __name__ == "__main__":
    sys.exit(main())
