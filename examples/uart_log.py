#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Decode a serial line (UART) on channel 1 and write its text with time stamps to a file.

Every record begins with the first character after a pause, so messages with pauses between them are logged
completely.  It ends at Ctrl+C.

python uart_log.py --baud 115200 --level 1.5 log.txt
python uart_log.py --demo --messages 5 log.txt
"""

import argparse
import datetime

from scopestudio.automation.script import ScopeError, open_scope


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("file", help="text file; new lines are added at its end")
    parser.add_argument("--baud", type=float, default=115200)
    parser.add_argument("--level", type=float, default=1.5, help="threshold between low and high in volts")
    parser.add_argument("--length", type=int, default=64, help="longest message in characters")
    parser.add_argument("--messages", type=int, default=0, help="stop after this many; 0 = never")
    parser.add_argument("--demo", action="store_true", help="use the demo device")
    args = parser.parse_args()

    character = 10 / args.baud  # start bit, 8 data bits, stop bit
    with open_scope(demo=args.demo) as scope, open(args.file, "a", encoding="utf-8") as log:
        if args.demo:
            scope.signal("CH1", "uart", baud=args.baud)
        scope.set(
            {
                "ch2.enabled": False,
                "ch1.volts_per_div": 1,
                "timebase.seconds_per_div": args.length * character / 9,
                "trigger.position": 0.05,
                "trigger.type": "nth_edge",  # the first falling edge after a pause is a start bit
                "trigger.nth": 1,
                "trigger.slope": "falling",
                "trigger.level": args.level,
                "trigger.time_min": 2 * character,
                "trigger.mode": "normal",
            }
        )
        count = 0
        while args.messages == 0 or count < args.messages:
            try:
                frame = scope.capture(timeout=5)
            except ScopeError:
                continue  # nothing was sent; go on listening
            found = scope.decode("uart", {"tx": "CH1"}, baud=args.baud)
            # A packet ends at the first pause.  What follows it gets a record of its own or is not complete.
            packet = next((a for a in found if a.kind == "packet" and a.t_start > -character), None)
            if packet is None:
                continue
            data = bytes(value & 0xFF for value in packet.detail["data"])
            errors = sum(a.error for a in found if packet.t_start <= a.t_start < packet.t_stop)
            when = datetime.datetime.fromtimestamp(frame.wall_time).isoformat(timespec="milliseconds")
            line = f"{when}  {data.decode('utf-8', 'backslashreplace')!r}" + (
                f"  {errors} errors" if errors else ""
            )
            print(line)
            log.write(line + "\n")
            log.flush()
            count += 1


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")
