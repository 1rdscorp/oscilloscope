#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture records and save each one as a CSV file.

python capture_to_csv.py --count 5 --volts 0.5 --time 200us --level 0.1
python capture_to_csv.py --demo
"""

import argparse
from pathlib import Path

from scopestudio.automation.script import ScopeError, open_scope


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--count", type=int, default=3, help="number of records")
    parser.add_argument("--volts", default="1", help="volts per division, e.g. 500m")
    parser.add_argument("--time", default="1ms", help="seconds per division, e.g. 200us")
    parser.add_argument("--level", default="1", help="trigger level in volts")
    parser.add_argument("--timeout", type=float, default=10, help="seconds to wait for a trigger")
    parser.add_argument("--folder", type=Path, default=Path("captures"))
    parser.add_argument("--demo", action="store_true", help="use the demo device")
    args = parser.parse_args()

    args.folder.mkdir(parents=True, exist_ok=True)
    with open_scope(demo=args.demo) as scope:
        scope.set(
            {
                "ch1.volts_per_div": args.volts,
                "timebase.seconds_per_div": args.time,
                "trigger.level": args.level,
                "trigger.mode": "normal",
            }
        )
        for number in range(1, args.count + 1):
            try:
                scope.capture(timeout=args.timeout)
            except ScopeError as error:
                print(error)
                break
            path = scope.save(args.folder.absolute() / f"capture_{number:03}.csv", traces=["CH1"])
            print(f"{path.name}: {scope.measure('freq'):.6g} Hz, {scope.measure('vpp'):.4g} V peak-peak")


if __name__ == "__main__":
    main()
