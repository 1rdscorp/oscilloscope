#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Log measurements for hours or weeks.

One line per interval goes to a CSV file; at midnight a new file begins.  When the scope is unplugged the
logger waits until it is back.  Start it again after a restart of the computer and it goes on in the same file.

python long_term_logger.py --interval 10 --folder logs CH1.vavg CH1.vrms_ac CH2.freq
python long_term_logger.py --demo --interval 0.2 --duration 2 CH1.freq CH1.vpp
"""

import argparse
import math
import time
from pathlib import Path

from scopestudio.automation.script import ScopeError, open_scope
from scopestudio.dsp.measurements import unit_for
from scopestudio.io.logger import Column, Limit, MeasurementLogger


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("items", nargs="+", help="channel and measurement, e.g. CH1.vavg")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between two lines")
    parser.add_argument(
        "--duration", type=float, default=math.inf, help="seconds; the default is until Ctrl+C"
    )
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--alarm-above", type=float, help="print a message when the first value exceeds this")
    parser.add_argument(
        "--set", action="append", default=[], metavar="PATH=VALUE", help="setting of the scope"
    )
    parser.add_argument("--demo", action="store_true", help="use the demo device")
    args = parser.parse_args()

    items = [item.rpartition(".")[::2] for item in args.items]  # [("CH1", "vavg"), ...]
    columns = [Column(item, unit_for(kind)) for item, (_, kind) in zip(args.items, items, strict=True)]
    limits = [Limit(args.items[0], "above", high=args.alarm_above)] if args.alarm_above is not None else []
    args.folder.mkdir(parents=True, exist_ok=True)

    log = MeasurementLogger(
        args.folder / "measurements.csv",
        columns,
        interval_s=args.interval,
        limits=limits,
        on_alarm=lambda alarm: print(
            f"{alarm.limit.column} is {alarm.value:.6g}: {'ALARM' if alarm.active else 'normal again'}"
        ),
        rotate_daily=True,
    )
    with open_scope(demo=args.demo) as scope:
        scope.set(dict(entry.split("=", 1) for entry in args.set))
        scope.run()
        log.start()
        begin = time.monotonic()
        try:
            while time.monotonic() - begin < args.duration:
                try:
                    scope.wait(timeout=10)
                except ScopeError:
                    print("No data from the scope, waiting...")  # it reconnects by itself
                    continue
                log.update(
                    {
                        name: scope.measure(kind, source)
                        for name, (source, kind) in zip(args.items, items, strict=True)
                    }
                )
                if log.error:
                    print(log.error)  # e.g. disk full; the lines wait in memory
                scope.sleep(min(args.interval / 2, 1.0))
        except KeyboardInterrupt:
            print("Stopped.")
        finally:
            log.close()


if __name__ == "__main__":
    main()
