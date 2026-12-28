#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Read a waveform through PyVISA, like from a bench oscilloscope.

    pip install pyvisa pyvisa-py numpy

Start the server first, in the preferences of the program or with ``scopestudio-cli scpi --demo``.
LabVIEW and MATLAB use the same address: TCPIP0::127.0.0.1::5025::SOCKET with line feed as termination character.
"""

import argparse

import numpy as np
import pyvisa


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--address", default="TCPIP0::127.0.0.1::5025::SOCKET")
    args = parser.parse_args()

    # "@py" uses pyvisa-py; leave it out to use the VISA library of NI or Keysight.
    scope = pyvisa.ResourceManager("@py").open_resource(
        args.address, read_termination="\n", write_termination="\n", timeout=10_000
    )
    print(scope.query("*IDN?"))

    scope.query(":AUToset;*OPC?")
    scope.query(":SINGle;*OPC?")

    scope.write(":WAVeform:SOURce CH1;FORMat REAL")
    volts = scope.query_binary_values(":WAVeform:DATA?", datatype="f", container=np.array)
    step = float(scope.query(":WAVeform:XINCrement?"))
    start = float(scope.query(":WAVeform:XORigin?"))
    seconds = start + step * np.arange(len(volts))
    print(f"{len(volts)} samples from {seconds[0]:.6g} s to {seconds[-1]:.6g} s")

    frequency, amplitude = scope.query_ascii_values(":MEASure:FREQuency? CH1;VPP? CH1", separator=";")
    print(f"{frequency:.6g} Hz, {amplitude:.4g} V peak-peak")
    print("Error queue:", scope.query(":SYSTem:ERRor?"))


if __name__ == "__main__":
    main()
