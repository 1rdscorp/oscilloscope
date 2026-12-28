# Remote control with SCPI

<!-- Generated from src/scopestudio/automation/scpi.py. Do not edit; run: python -m scopestudio.automation.scpi > docs/SCPI.md -->

Scope Studio 6022 understands SCPI commands on a TCP socket, like bench oscilloscopes with a LAN port do. Any language that can
open a socket can control it. The server is **off** until it is switched on in the preferences, or started without a
window:

```
scopestudio-cli scpi --demo
```

(In the installed Windows program the command line tool is `ScopeStudio6022-cli.exe` in the program folder.)

It listens on **127.0.0.1**, port **5025**, so only programs on the same computer can connect. There is no password:
if you make it listen on another address, everybody in that network can control the scope. SCPI commands cannot start
programs and cannot read or write files other than presets. Up to 8 clients can be connected.

VISA address for PyVISA, LabVIEW and MATLAB: `TCPIP0::127.0.0.1::5025::SOCKET` with line feed (`\n`) as termination
character for reading and writing.

```python
import pyvisa
scope = pyvisa.ResourceManager().open_resource(
    "TCPIP0::127.0.0.1::5025::SOCKET", read_termination="\n", write_termination="\n"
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
  `:channel1:scale`. Parts in `[ ]` may be left out, of `{A|B}` one is written. `<n>` is a number, 1 if left out.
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
  0.5 s after the waiting has begun ends it. `*WAI` holds the following commands back until then; `:STOP`, `:FORCe`,
  `*TRG`, `*CLS` and `*RST` get through.

## Common commands (IEEE 488.2)

Every connection has its own status registers and its own error queue.

| Command | Answer | Meaning |
|---|---|---|
| `*IDN?` | `program,model,serial number,version` | Who are you. |
| `*RST` |  | Stop, and factory settings for everything but the display and the device. |
| `*CLS` |  | Empty the error queue and the event register. |
| `*OPC`<br>`*OPC?` | `1` | Set bit 0 of the event register when the pending acquisition is complete; the query answers 1 at that moment. `:SINGle;*OPC?` is how to wait for a trigger. |
| `*WAI` |  | Execute the following commands only when the pending acquisition is complete. |
| `*TRG` |  | Same as `:FORCe`. |
| `*TST?` | `0 = passed, 1 = failed` | Quick check of the analysis. `scopestudio-cli self-test` checks everything. |
| `*ESR?` | `<n>` | Read and clear the event register: 1 operation complete, 4 query, 8 device, 16 execution, 32 command error, 128 power on. |
| `*ESE <n>`<br>`*ESE?` | `<n>` | Mask of events that set bit 5 of the status byte. |
| `*SRE <n>`<br>`*SRE?` | `<n>` | Mask of status bits that set bit 6 of the status byte. |
| `*STB?` | `<n>` | Status byte: 4 error queue not empty, 32 event, 64 summary. |
| `*OPT?` | `0` | Installed options; there are none. |
| `*LRN?` | `<command>` | A command that restores the present settings. |

## Run control

| Command | Answer | Meaning |
|---|---|---|
| `:RUN` |  | Acquire continuously. |
| `:STOP` |  | Stop; the last record stays and can be read. |
| `:SINGle` |  | Arm for one acquisition. Wait for it with `*OPC?`. |
| `:{FORCe\|TFORce\|TRIGger:FORCe}` |  | Take a record now, without a trigger. |
| `:{AUToscale\|AUToset}` |  | Find a set-up for the connected signals. Takes about half a second. Error -200 if there is no signal. |
| `:TRIGger:STATus?` | `STOP\|WAIT\|TD\|AUTO\|ROLL\|NODEV\|ERROR` | What the instrument is doing: stopped, waiting for a trigger, triggered, running without trigger, rolling, no device, error. |
| `:STATus:OPERation:CONDition?` | `<n>` | Bit 3 (8): running. Bit 5 (32): waiting for a trigger. |

## Channels

`<n>` is 1 or 2.

| Command | Answer | Meaning |
|---|---|---|
| `:CHANnel<n>[:DISPlay] ON\|OFF`<br>`:CHANnel<n>[:DISPlay]?` | `1\|0` | Channel on or off. |
| `:CHANnel<n>:SCALe <units>\|MIN\|MAX`<br>`:CHANnel<n>:SCALe? [MIN\|MAX\|DEF]` | `<units>` | Volts (or other units) per division at the probe tip. With a ×1 probe 5 mV to 5 V. |
| `:CHANnel<n>:POSition <div>`<br>`:CHANnel<n>:POSition? [MIN\|MAX\|DEF]` | `<div>` | Position of the zero line above the middle of the screen in divisions. Range: -100 div to 100 div. |
| `:CHANnel<n>:OFFSet <units>`<br>`:CHANnel<n>:OFFSet?` | `<units>` | The same position in units of the channel. |
| `:CHANnel<n>:COUPling DC\|AC\|GND`<br>`:CHANnel<n>:COUPling?` | `DC\|AC\|GND` | AC is done in software unless the unit has the AC modification. |
| `:CHANnel<n>:PROBe <factor>`<br>`:CHANnel<n>:PROBe? [MIN\|MAX\|DEF]` | `<factor>` | Attenuation of the probe, 10 for ×10. Range: 1e-06 to 1000000. |
| `:CHANnel<n>:INVert ON\|OFF`<br>`:CHANnel<n>:INVert?` | `1\|0` | Turn the signal upside down. |
| `:CHANnel<n>:LABel <string>`<br>`:CHANnel<n>:LABel?` | `<string>` | Name shown at the trace. |
| `:CHANnel<n>:COLor "#RRGGBB"\|""`<br>`:CHANnel<n>:COLor?` | `"#RRGGBB"\|""` | Colour of the trace, empty = colour of the theme. |
| `:CHANnel<n>:UNITs <string>`<br>`:CHANnel<n>:UNITs?` | `<string>` | Unit of the channel, e.g. "A". |
| `:CHANnel<n>:UNITs:PERVolt <factor>`<br>`:CHANnel<n>:UNITs:PERVolt? [MIN\|MAX\|DEF]` | `<factor>` | Units per volt of a current clamp or sensor, applied after the probe factor. Range: -1000000000 to 1000000000. |
| `:CHANnel<n>:UNITs:ZERO <units>`<br>`:CHANnel<n>:UNITs:ZERO? [MIN\|MAX\|DEF]` | `<units>` | What the sensor shows at 0 V. Range: -1000000000 to 1000000000. |
| `:CHANnel<n>:ZERO <V>`<br>`:CHANnel<n>:ZERO? [MIN\|MAX\|DEF]` | `<V>` | Correction added to the reading, volts at the BNC. Range: -10 V to 10 V. |
| `:CHANnel<n>:SKEW <s>`<br>`:CHANnel<n>:SKEW? [MIN\|MAX\|DEF]` | `<s>` | Delay of the trace to compensate cables; positive draws it later. Range: -1 s to 1 s. |
| `:CHANnel<n>:RANGe AUTO\|5V\|2V5\|1V\|500MV`<br>`:CHANnel<n>:RANGe?` | `AUTO\|5V\|2V5\|1V\|500MV` | Input range (±) of the ADC at the BNC. AUTO follows the scale. |
| `:CHANnel<n>:BANDwidth[:LIMit] <Hz>\|OFF`<br>`:CHANnel<n>:BANDwidth[:LIMit]?` | `<Hz>` | Low-pass filter: a shortcut for the filter commands. 0 = off. |
| `:CHANnel<n>:FILTer:TYPE NONE\|LPASs\|HPASs\|BPASs\|BSTop`<br>`:CHANnel<n>:FILTer:TYPE?` | `NONE\|LPAS\|HPAS\|BPAS\|BST` | Digital filter: none, low, high, band pass, band stop. |
| `:CHANnel<n>:FILTer:LOW <Hz>`<br>`:CHANnel<n>:FILTer:LOW? [MIN\|MAX\|DEF]` | `<Hz>` | Corner of the high pass, lower corner of the band filters. Range: 1 mHz to 50 MHz. |
| `:CHANnel<n>:FILTer:HIGH <Hz>`<br>`:CHANnel<n>:FILTer:HIGH? [MIN\|MAX\|DEF]` | `<Hz>` | Corner of the low pass, upper corner of the band filters. Range: 1 mHz to 50 MHz. |
| `:CHANnel<n>:FILTer:ORDer <n>`<br>`:CHANnel<n>:FILTer:ORDer? [MIN\|MAX\|DEF]` | `<n>` | Order of the filter. Range: 1 to 12. |
| `:CHANnel<n>:FILTer:DESign butterworth\|bessel\|chebyshev1\|elliptic`<br>`:CHANnel<n>:FILTer:DESign?` | `butterworth\|bessel\|chebyshev1\|elliptic` | Shape of the filter. |
| `:CHANnel<n>:FILTer:ZPHase ON\|OFF`<br>`:CHANnel<n>:FILTer:ZPHase?` | `1\|0` | Filter without delay. |

## Time base

| Command | Answer | Meaning |
|---|---|---|
| `:TIMebase[:MAIN]:SCALe <s>`<br>`:TIMebase[:MAIN]:SCALe? [MIN\|MAX\|DEF]` | `<s>` | Seconds per division. Range: 5 ns to 1000 s. |
| `:TIMebase:{DELay\|OFFSet} <s>`<br>`:TIMebase:{DELay\|OFFSet}? [MIN\|MAX\|DEF]` | `<s>` | Time between the trigger event and t = 0. Range: -10000 s to 10000 s. |
| `:{TIMebase\|TRIGger}:POSition <percent>`<br>`:{TIMebase\|TRIGger}:POSition? [MIN\|MAX\|DEF]` | `<percent>` | Place of the trigger on the screen: 0 = left edge, 50 = middle, 100 = right edge. Range: 0 % to 100 %. |
| `:TIMebase:SRATe <S/s>\|AUTO`<br>`:TIMebase:SRATe? [MIN\|MAX\|DEF]` | `<S/s>` | Wanted sample rate; 0 = AUTO. `:ACQuire:SRATe?` tells the real one. Range: 1 S/s to 48 MS/s. |
| `:TIMebase:POINts <n>\|AUTO`<br>`:TIMebase:POINts? [MIN\|MAX\|DEF]` | `<n>` | Wanted samples per channel; 0 = AUTO. Range: 100 pts to 16777216 pts. |
| `:TIMebase:ROLL AUTO\|ON\|OFF`<br>`:TIMebase:ROLL?` | `AUTO\|ON\|OFF` | Roll mode; AUTO rolls from 200 ms per division on. |
| `:TIMebase:VIEW <s>`<br>`:TIMebase:VIEW? [MIN\|MAX\|DEF]` | `<s>` | How far the screen is moved along a stopped record; 0 = around the trigger. The next acquisition sets it back. Range: -1000000 s to 1000000 s. |
| `:TIMebase:ZOOM[:STATe] ON\|OFF`<br>`:TIMebase:ZOOM[:STATe]?` | `1\|0` | Zoom window. |
| `:TIMebase:ZOOM:CENTer <s>`<br>`:TIMebase:ZOOM:CENTer? [MIN\|MAX\|DEF]` | `<s>` | Middle of the zoom window relative to the trigger. Range: -1000000 s to 1000000 s. |
| `:TIMebase:ZOOM:SCALe <s>`<br>`:TIMebase:ZOOM:SCALe? [MIN\|MAX\|DEF]` | `<s>` | Seconds per division of the zoom window. Range: 1 ps to 1000 s. |

## Trigger

The scope has no trigger hardware; all types run in software on the sample stream. Every type uses the common settings that make sense for it: source, slope or polarity, level(s) and the time condition.

| Command | Answer | Meaning |
|---|---|---|
| `:TRIGger:TYPE EDGE\|PULSe\|RUNT\|WINDow\|SLOPe\|TIMeout\|INTerval\|NEDGe\|PATTern\|SERial\|VIDeo`<br>`:TRIGger:TYPE?` | `EDGE\|PULS\|RUNT\|WIND\|SLOP\|TIM\|INT\|NEDG\|PATT\|SER\|VID` | What to trigger on. |
| `:TRIGger:MODE AUTO\|NORMal\|SINGle\|FREE`<br>`:TRIGger:MODE?` | `AUTO\|NORM\|SING\|FREE` | AUTO runs without a trigger after a while, NORMal waits, SINGle stops after one record, FREE does not look for triggers. |
| `:TRIGger[:EDGE]:SOURce CH<n>\|MATH<n>`<br>`:TRIGger[:EDGE]:SOURce?` | `CH<n>\|MATH<n>` | Trace to look at. |
| `:TRIGger[:EDGE]:{SLOPe\|POLarity} RISing\|FALLing\|EITHer`<br>`:TRIGger[:EDGE]:{SLOPe\|POLarity}?` | `RIS\|FALL\|EITH` | Edge, or polarity of pulses: RISing = positive. |
| `:TRIGger[:EDGE]:LEVel[:HIGH] <level>`<br>`:TRIGger[:EDGE]:LEVel[:HIGH]? [MIN\|MAX\|DEF]` | `<level>` | Trigger level in units of the source; the upper one for runt, window and slope. Range: -1 MV to 1 MV. |
| `:TRIGger:LEVel:LOW <level>`<br>`:TRIGger:LEVel:LOW? [MIN\|MAX\|DEF]` | `<level>` | Lower level for runt, window and slope. Range: -1 MV to 1 MV. |
| `:TRIGger:LEVel:HALF` |  | Set the level to the middle of the present waveform. |
| `:TRIGger[:EDGE]:COUPling DC\|AC\|LFReject\|HFReject\|NOISereject`<br>`:TRIGger[:EDGE]:COUPling?` | `DC\|AC\|LFR\|HFR\|NOIS` | What the trigger sees of the signal. |
| `:TRIGger:HYSTeresis <div>`<br>`:TRIGger:HYSTeresis? [MIN\|MAX\|DEF]` | `<div>` | How far the signal must leave the level before it can trigger again. Range: 0 div to 8 div. |
| `:TRIGger:HOLDoff <s>`<br>`:TRIGger:HOLDoff? [MIN\|MAX\|DEF]` | `<s>` | Shortest time between two triggers. Range: 0 s to 1000 s. |
| `:TRIGger:AUTO:TIMeout <s>`<br>`:TRIGger:AUTO:TIMeout? [MIN\|MAX\|DEF]` | `<s>` | How long the AUTO mode waits for a trigger. Range: 1 ms to 1000 s. |
| `:TRIGger:TIME:CONDition LESS\|GREater\|EQUal\|INSide\|OUTSide`<br>`:TRIGger:TIME:CONDition?` | `LESS\|GRE\|EQU\|INS\|OUTS` | Time condition of pulse, runt, slope, interval and pattern. INSide and OUTSide use both limits, the others the lower one. |
| `:TRIGger:TIME[:LOWer] <s>`<br>`:TRIGger:TIME[:LOWer]? [MIN\|MAX\|DEF]` | `<s>` | Time limit; also the pause for timeout and Nth edge. Range: 0 s to 1000 s. |
| `:TRIGger:TIME:UPPer <s>`<br>`:TRIGger:TIME:UPPer? [MIN\|MAX\|DEF]` | `<s>` | Second time limit. Range: 0 s to 1000 s. |
| `:TRIGger:WINDow:CROSsing ENTer\|LEAVe`<br>`:TRIGger:WINDow:CROSsing?` | `ENT\|LEAV` | Window: trigger on entering or on leaving the range between the levels. |
| `:TRIGger:NEDGe:COUNt <n>`<br>`:TRIGger:NEDGe:COUNt? [MIN\|MAX\|DEF]` | `<n>` | Nth edge after a pause. Range: 1 to 1000000. |
| `:TRIGger:PATTern:CHANnel1 X\|H\|L\|R\|F`<br>`:TRIGger:PATTern:CHANnel1?` | `X\|H\|L\|R\|F` | High, low, don't care, rising or falling edge. |
| `:TRIGger:PATTern:CHANnel2 X\|H\|L\|R\|F`<br>`:TRIGger:PATTern:CHANnel2?` | `X\|H\|L\|R\|F` | The same for channel 2. |
| `:TRIGger:PATTern:LEVel1 <level>`<br>`:TRIGger:PATTern:LEVel1? [MIN\|MAX\|DEF]` | `<level>` | Logic level of channel 1 for the pattern. Range: -1 MV to 1 MV. |
| `:TRIGger:PATTern:LEVel2 <level>`<br>`:TRIGger:PATTern:LEVel2? [MIN\|MAX\|DEF]` | `<level>` | Logic level of channel 2 for the pattern. Range: -1 MV to 1 MV. |
| `:TRIGger:PATTern:WHEN ENTRy\|EXIT`<br>`:TRIGger:PATTern:WHEN?` | `ENTR\|EXIT` | Trigger when the pattern begins or when it ends. |
| `:TRIGger:VIDeo:STANdard PAL\|NTSC`<br>`:TRIGger:VIDeo:STANdard?` | `PAL\|NTSC` | Television standard. |
| `:TRIGger:VIDeo:LINE <n>\|ANY\|ODD\|EVEN`<br>`:TRIGger:VIDeo:LINE? [MIN\|MAX\|DEF]` | `<n>` | Line number, any line, or the start of a field (-1 = odd, -2 = even). Range: -2 to 625. |
| `:TRIGger:SERial:PROTocol <protocol>`<br>`:TRIGger:SERial:PROTocol?` | `<protocol>` | Protocol for the serial trigger; a new one resets its options. |
| `:TRIGger:SERial:EVENt <event>`<br>`:TRIGger:SERial:EVENt?` | `<event>` | What to look for, see the list of protocols. |
| `:TRIGger:SERial:VALue <n>\|ANY`<br>`:TRIGger:SERial:VALue? [MIN\|MAX\|DEF]` | `<n>` | Value of the data or address; -1 = any. Range: -1 to 9223372036854775807. |
| `:TRIGger:SERial:MASK <n>`<br>`:TRIGger:SERial:MASK? [MIN\|MAX\|DEF]` | `<n>` | Bits of the value that count, e.g. `#HF0`. Range: 0 to 9223372036854775807. |
| `:TRIGger:SERial:OPTion <option>,<value>`<br>`:TRIGger:SERial:OPTion? <option>` | `<value>` | Option of the decoder, see the list of protocols. |
| `:TRIGger:SERial:LINE <line>,CH<n>\|MATH<n>\|REF<n>\|NONE`<br>`:TRIGger:SERial:LINE? <line>` | `CH<n>\|MATH<n>\|REF<n>\|NONE` | Trace that carries a line. Without any assignment the lines are taken in order. The query says AUTO then. |
| `:TRIGger:SERial:THReshold CH<n>\|MATH<n>\|REF<n>,<level>\|AUTO`<br>`:TRIGger:SERial:THReshold? CH<n>\|MATH<n>\|REF<n>` | `<level>\|AUTO` | Logic level of a trace. |

## Acquisition

| Command | Answer | Meaning |
|---|---|---|
| `:ACQuire:{TYPE\|MODE} SAMPle\|NORMal\|PEAK\|HRESolution\|AVERage\|ENVelope\|ETS`<br>`:ACQuire:{TYPE\|MODE}?` | `SAMP\|PEAK\|HRES\|AVER\|ENV\|ETS` | Plain samples (both words), peak detect, high resolution, average, envelope, equivalent-time sampling. |
| `:ACQuire:AVERage:COUNt <n>`<br>`:ACQuire:AVERage:COUNt? [MIN\|MAX\|DEF]` | `<n>` | Records in an average. Range: 2 to 65536. |
| `:ACQuire:HRESolution:BITS <bits>\|AUTO`<br>`:ACQuire:HRESolution:BITS? [MIN\|MAX\|DEF]` | `<bits>` | Bits to gain by high resolution; 0 = AUTO. Range: 0 to 8. |
| `:ACQuire:ENVelope:COUNt <n>\|INFinite`<br>`:ACQuire:ENVelope:COUNt? [MIN\|MAX\|DEF]` | `<n>` | Records in an envelope; 0 = infinite. Range: 0 to 65536. |
| `:ACQuire:SEGMents <n>`<br>`:ACQuire:SEGMents? [MIN\|MAX\|DEF]` | `<n>` | Fill this many segments, then stop; 1 = off. Range: 1 to 10000. |
| `:ACQuire:SRATe?` | `<S/s>` | Sample rate that is really used, after decimation. |
| `:ACQuire:POINts?` | `<n>` | Samples per channel of a record while running. |
| `:ACQuire:NOTes?` | `<string>,...` | Why the acquisition differs from what was asked for. |
| `:ACQuire:STATistics?` | `<JSON>` | Frames and triggers per second, link quality, losses. |
| `:ACQuire:HISTory:DEPTh <n>`<br>`:ACQuire:HISTory:DEPTh? [MIN\|MAX\|DEF]` | `<n>` | Records to remember. Range: 0 to 100000. |
| `:ACQuire:HISTory:COUNt?` | `<n>` | Records in the history. |
| `:ACQuire:HISTory:SHOW <n>` |  | Stop and show a record of the history: 1 = newest. |

## Waveform data

These settings belong to the connection. Stop the scope before reading (`:STOP` or `:SINGle;*OPC?`), so that
preamble, data and measurements describe the same record.

* `ASCii`: numbers separated by commas; a missing sample is `9.91E37`.
* `REAL`: block of 32-bit floating-point numbers in units of the trace; a missing sample is NaN.
* `BYTE`, `WORD`: block of unsigned codes. `value = (code - yreference) * yincrement + yorigin`. Code 0 marks a missing
  sample. `BYTE` loses nothing for plain 8-bit records, because one code is one step of the ADC; use `WORD` or `REAL`
  for high resolution, averages, filtered traces and math.

A block is `#9`, nine digits with the number of bytes, the bytes, and a line feed.

Preamble fields: format (0 BYTE, 1 WORD, 2 REAL, 4 ASCii), type (0 samples, 1 minimum, 2 maximum), points, number of
averages, seconds per point, time of the first point, index of that point (always 0), then the three numbers of the
formula above. `time = xorigin + (index - xreference) * xincrement`.

| Command | Answer | Meaning |
|---|---|---|
| `:WAVeform:SOURce CH<n>\|MATH<n>\|REF<n>`<br>`:WAVeform:SOURce?` | `CH<n>\|MATH<n>\|REF<n>` | Trace to read. |
| `:WAVeform:FORMat ASCii\|BYTE\|WORD\|REAL`<br>`:WAVeform:FORMat?` | `ASC\|BYTE\|WORD\|REAL` | Numbers as text, unsigned 8-bit or 16-bit codes, or 32-bit floating point. |
| `:WAVeform:BORDer LSBFirst\|MSBFirst`<br>`:WAVeform:BORDer?` | `LSBF\|MSBF` | Byte order of WORD and REAL. PCs and PyVISA want LSBFirst, the default. |
| `:WAVeform:TYPE NORMal\|MINimum\|MAXimum`<br>`:WAVeform:TYPE?` | `NORM\|MIN\|MAX` | Samples, or the lower or upper envelope of peak detect and envelope mode. |
| `:WAVeform:RANGe SCReen\|RECord`<br>`:WAVeform:RANGe?` | `SCR\|REC` | What the screen shows, or the whole record. After a stop that is everything in the memory, up to 4 million samples, or the whole record if a longer one is chosen. |
| `:WAVeform:STARt <n>`<br>`:WAVeform:STARt?` | `<n>` | First sample of the range, counted from 1. Range: 1 to 1000000000. |
| `:WAVeform:STOP <n>\|MAXimum`<br>`:WAVeform:STOP?` | `<n>` | Last sample; 0 = MAX = end of the range. Range: 1 to 1000000000. |
| `:WAVeform:POINts <n>\|MAXimum`<br>`:WAVeform:POINts?` | `<n>` | Send at most this many points by leaving out samples; 0 = MAX = all. Range: 1 to 1000000000. |
| `:WAVeform:PREamble?` | `<format>,<type>,<points>,<count>,<xinc>,<xorigin>,<xref>,<yinc>,<yorigin>,<yref>` | Everything needed to convert the data, see above. |
| `:WAVeform:DATA?` | `<block> or numbers separated by commas` | The samples. |
| `:WAVeform:XINCrement?` | `<s>` | Seconds between two points. |
| `:WAVeform:XORigin?` | `<s>` | Time of the first point; the trigger is at 0. |
| `:WAVeform:YINCrement?` | `<units>` | Units per code of BYTE and WORD. |
| `:WAVeform:YORigin?` | `<units>` | Value of the reference code. |
| `:WAVeform:YREFerence?` | `<n>` | Reference code. |
| `:WAVeform:UNITs?` | `<string>` | Unit of the values. |

## Measurements

`:MEASure:VPP? CH1` measures the newest record at once; nothing has to be switched on. The kinds are listed below. A value that cannot be measured is `9.91E37`. Measurements with statistics are added as items first.

| Command | Answer | Meaning |
|---|---|---|
| `:MEASure[:VALue]? <kind>[,<source>[,<source2>]]` | `<number>` | Measure at once. `<kind>` may also be part of the header: `:MEASure:VPP? CH2`. |
| `:MEASure:CATalog?` | `<kind>,...` | All kinds of measurements. |
| `:MEASure:ITEM <kind>[,<source>[,<source2>]]`<br>`:MEASure:ITEM? <kind>[,<source>[,<source2>]]` | `<number>` | Add a measurement with statistics to the display; the query gives its present value. |
| `:MEASure:STATistic:ITEM? CURRent\|MEAN\|MINimum\|MAXimum\|STDev\|COUNt,<kind>[,<source>[,<source2>]]` | `<number>` | Statistics of an item. |
| `:MEASure:STATistic:RESet` |  | Start all statistics again. |
| `:MEASure:STATistic[:STATe] ON\|OFF`<br>`:MEASure:STATistic[:STATe]?` | `1\|0` | Collect statistics. |
| `:MEASure:LIST?` | `<JSON>` | The items. |
| `:MEASure:CLEar [<n>]` |  | Remove all items, or the one with this number. |
| `:MEASure:GATE SCReen\|ZOOM\|CURSors\|RECord`<br>`:MEASure:GATE?` | `SCR\|ZOOM\|CURS\|REC` | Part of the record that is measured. |
| `:MEASure:THResholds <low>,<middle>,<high>`<br>`:MEASure:THResholds?` | `<low>,<middle>,<high>` | Lower, middle and upper threshold in percent of the amplitude, for edges and widths. |

## Math channels

`<n>` is 1 to 4. The functions are described in the manual.

| Command | Answer | Meaning |
|---|---|---|
| `:MATH<n>[:DISPlay] ON\|OFF`<br>`:MATH<n>[:DISPlay]?` | `1\|0` | Math trace on or off. |
| `:MATH<n>:{EXPRession\|DEFine} <string>`<br>`:MATH<n>:{EXPRession\|DEFine}?` | `<string>` | What to compute, e.g. `"CH1 * CH2"`. Mistakes are reported at once. |
| `:MATH<n>:SCALe <units>`<br>`:MATH<n>:SCALe? [MIN\|MAX\|DEF]` | `<units>` | Units per division. Range: 1e-15 to 1e+15. |
| `:MATH<n>:POSition <div>`<br>`:MATH<n>:POSition? [MIN\|MAX\|DEF]` | `<div>` | Position of the zero line in divisions. Range: -100 div to 100 div. |
| `:MATH<n>:UNITs <string>`<br>`:MATH<n>:UNITs?` | `<string>` | Unit; empty = worked out from the expression. |
| `:MATH<n>:LABel <string>`<br>`:MATH<n>:LABel?` | `<string>` | Name shown at the trace. |
| `:MATH<n>:COLor "#RRGGBB"\|""`<br>`:MATH<n>:COLor?` | `"#RRGGBB"\|""` | Colour, empty = colour of the theme. |
| `:MATH<n>:ERRor?` | `<string>` | Why there is no trace. |

## Spectrum

`FFT` may be written instead of `SPECtrum`. Queries work without the spectrum being displayed; `<source>` is the first spectrum source unless given.

| Command | Answer | Meaning |
|---|---|---|
| `:{SPECtrum\|FFT}[:STATe] ON\|OFF`<br>`:{SPECtrum\|FFT}[:STATe]?` | `1\|0` | Compute and show the spectrum with every record. |
| `:{SPECtrum\|FFT}:SOURce <source>,...`<br>`:{SPECtrum\|FFT}:SOURce?` | `<source>,...` | One or more traces. |
| `:{SPECtrum\|FFT}:WINDow rectangular\|bartlett\|hann\|hamming\|blackman\|blackman-harris\|nuttall\|flattop\|kaiser\|gaussian\|tukey\|cosine\|bohman\|parzen`<br>`:{SPECtrum\|FFT}:WINDow?` | `rectangular\|bartlett\|hann\|hamming\|blackman\|blackman-harris\|nuttall\|flattop\|kaiser\|gaussian\|tukey\|cosine\|bohman\|parzen` | Window function. |
| `:{SPECtrum\|FFT}:UNITs dBV\|dBu\|dBm\|dBc\|Vrms\|Vpk\|dBV/rtHz\|V/rtHz`<br>`:{SPECtrum\|FFT}:UNITs?` | `dBV\|dBu\|dBm\|dBc\|Vrms\|Vpk\|dBV/rtHz\|V/rtHz` | Unit of the level. |
| `:{SPECtrum\|FFT}:LOAD <ohm>`<br>`:{SPECtrum\|FFT}:LOAD? [MIN\|MAX\|DEF]` | `<ohm>` | Resistance for dBm. Range: 1 mohm to 1 Gohm. |
| `:{SPECtrum\|FFT}:POINts <n>\|AUTO`<br>`:{SPECtrum\|FFT}:POINts? [MIN\|MAX\|DEF]` | `<n>` | Length of the transform; 0 = AUTO = the whole record. Range: 16 pts to 4194304 pts. |
| `:{SPECtrum\|FFT}:DCRemove ON\|OFF`<br>`:{SPECtrum\|FFT}:DCRemove?` | `1\|0` | Leave out the mean value. |
| `:{SPECtrum\|FFT}:AVERage[:TYPE] OFF\|RMS\|EXPonential\|PEAKhold`<br>`:{SPECtrum\|FFT}:AVERage[:TYPE]?` | `OFF\|RMS\|EXP\|PEAK` | Averaging of spectra. |
| `:{SPECtrum\|FFT}:AVERage:COUNt <n>`<br>`:{SPECtrum\|FFT}:AVERage:COUNt? [MIN\|MAX\|DEF]` | `<n>` | Spectra in an average. Range: 1 to 10000. |
| `:{SPECtrum\|FFT}:FREQuency:STARt <Hz>`<br>`:{SPECtrum\|FFT}:FREQuency:STARt? [MIN\|MAX\|DEF]` | `<Hz>` | Left edge of the display and lower limit for peaks. Range: 0 Hz to 24 MHz. |
| `:{SPECtrum\|FFT}:FREQuency:STOP <Hz>`<br>`:{SPECtrum\|FFT}:FREQuency:STOP? [MIN\|MAX\|DEF]` | `<Hz>` | Right edge; 0 = half the sample rate. Range: 0 Hz to 24 MHz. |
| `:{SPECtrum\|FFT}:FREQuency:SCALe LINear\|LOGarithmic`<br>`:{SPECtrum\|FFT}:FREQuency:SCALe?` | `LIN\|LOG` | Frequency axis. |
| `:{SPECtrum\|FFT}:RLEVel <dB>`<br>`:{SPECtrum\|FFT}:RLEVel? [MIN\|MAX\|DEF]` | `<dB>` | Level at the top of the display. Range: -300 dB to 300 dB. |
| `:{SPECtrum\|FFT}:SCALe <dB>`<br>`:{SPECtrum\|FFT}:SCALe? [MIN\|MAX\|DEF]` | `<dB>` | Decibels per division. Range: 0.1 dB to 100 dB. |
| `:{SPECtrum\|FFT}:PEAK:COUNt <n>`<br>`:{SPECtrum\|FFT}:PEAK:COUNt? [MIN\|MAX\|DEF]` | `<n>` | Peaks to list. Range: 0 to 100. |
| `:{SPECtrum\|FFT}:PEAK:THReshold <dB>`<br>`:{SPECtrum\|FFT}:PEAK:THReshold? [MIN\|MAX\|DEF]` | `<dB>` | Smallest peak, relative to the largest. Range: -300 dB to 300 dB. |
| `:{SPECtrum\|FFT}:PEAK[:DATA]? [<source>]` | `<Hz>,<level>,<Hz>,<level>,...` | The strongest peaks, strongest first. |
| `:{SPECtrum\|FFT}:DATA? [<source>]` | `<numbers> or <block>` | Levels from 0 Hz to half the sample rate, as text or as a block of REAL as chosen with `:WAVeform:FORMat`. |
| `:{SPECtrum\|FFT}:XINCrement? [<source>]` | `<Hz>` | Hertz between two points. |
| `:{SPECtrum\|FFT}:QUALity? [<source>]` | `<JSON>` | All quality figures with a list of harmonics. |
| `:{SPECtrum\|FFT}:THD? [<source>]` | `<dB>` | Total harmonic distortion in dBc. |
| `:{SPECtrum\|FFT}:THDN? [<source>]` | `<dB>` | The same with noise. |
| `:{SPECtrum\|FFT}:SNR? [<source>]` | `<dB>` | Signal-to-noise ratio. |
| `:{SPECtrum\|FFT}:SINad? [<source>]` | `<dB>` | Signal to noise and distortion. |
| `:{SPECtrum\|FFT}:SFDR? [<source>]` | `<dB>` | Distance to the strongest spur. |
| `:{SPECtrum\|FFT}:ENOB? [<source>]` | `<bits>` | Effective number of bits. |

## Protocol decoders

`<n>` is 1 to 8. Protocols, lines, options and trigger events are listed below.

| Command | Answer | Meaning |
|---|---|---|
| `:DECode:CATalog?` | `<protocol>,...` | All protocols. |
| `:DECode:COUNt?` | `<n>` | Number of decoders. |
| `:DECode<n>:PROTocol <protocol>`<br>`:DECode<n>:PROTocol?` | `<protocol>` | Protocol of a decoder. The next free number adds a decoder. |
| `:DECode<n>:DELete` |  | Remove a decoder; those behind it move up. |
| `:DECode<n>[:STATe] ON\|OFF`<br>`:DECode<n>[:STATe]?` | `1\|0` | Decoder on or off. |
| `:DECode<n>:LABel <string>`<br>`:DECode<n>:LABel?` | `<string>` | Name shown at the decoded data. |
| `:DECode<n>:OPTion <option>,<value>`<br>`:DECode<n>:OPTion? <option>` | `<value>` | Option of the decoder, see the list of protocols. |
| `:DECode<n>:LINE <line>,CH<n>\|MATH<n>\|REF<n>\|NONE`<br>`:DECode<n>:LINE? <line>` | `CH<n>\|MATH<n>\|REF<n>\|NONE` | Trace that carries a line. Without any assignment the lines are taken in order. The query says AUTO then. |
| `:DECode<n>:THReshold CH<n>\|MATH<n>\|REF<n>,<level>\|AUTO`<br>`:DECode<n>:THReshold? CH<n>\|MATH<n>\|REF<n>` | `<level>\|AUTO` | Logic level of a trace. |
| `:DECode<n>:DATA? [<rows>]` | `<JSON>` | Decoded data of the newest record. `<rows>` limits it to some of bits, data, frame and warning, e.g. `"data\|warning"`. |
| `:DECode<n>:TEXT?` | `<string>,...` | Text of the data row. |
| `:DECode<n>:ERRors?` | `<n>` | Number of protocol errors in the newest record. |

## Mask test

| Command | Answer | Meaning |
|---|---|---|
| `:MASK[:STATe] ON\|OFF`<br>`:MASK[:STATe]?` | `1\|0` | Test every trigger. |
| `:MASK:SOURce CH<n>\|MATH<n>`<br>`:MASK:SOURce?` | `CH<n>\|MATH<n>` | Trace to test. |
| `:MASK:X <div>`<br>`:MASK:X? [MIN\|MAX\|DEF]` | `<div>` | Horizontal tolerance of `:MASK:CREate`. Range: 0 div to 5 div. |
| `:MASK:Y <div>`<br>`:MASK:Y? [MIN\|MAX\|DEF]` | `<div>` | Vertical tolerance of `:MASK:CREate`. Range: 0 div to 8 div. |
| `:MASK:CREate` |  | Make a mask around the present waveform. |
| `:MASK:CLEar` |  | Remove the mask. |
| `:MASK:DATA <JSON>`<br>`:MASK:DATA?` | `<JSON>` | The mask as JSON, the content of a mask file. |
| `:MASK:COUNt?` | `<passed>,<failed>` | Records that passed and failed. |
| `:MASK:RESet` |  | Set both counters to zero. |
| `:MASK:VERDict?` | `PASS\|FAIL\|NONE` | Verdict on the newest record. |
| `:MASK:FAIL:STOP ON\|OFF`<br>`:MASK:FAIL:STOP?` | `1\|0` | Stop at the first failure. |
| `:MASK:FAIL:BEEP ON\|OFF`<br>`:MASK:FAIL:BEEP?` | `1\|0` | Beep at every failure (program window only). |
| `:MASK:FAIL:SAVE ON\|OFF`<br>`:MASK:FAIL:SAVE?` | `1\|0` | Save failing records (program window only). |

## Cursors

| Command | Answer | Meaning |
|---|---|---|
| `:CURSor:MODE OFF\|TIME\|VOLTage\|BOTH\|TRACk`<br>`:CURSor:MODE?` | `OFF\|TIME\|VOLT\|BOTH\|TRAC` | Kind of cursors. |
| `:CURSor:SOURce CH<n>\|MATH<n>\|REF<n>`<br>`:CURSor:SOURce?` | `CH<n>\|MATH<n>\|REF<n>` | Trace of the voltage cursors. |
| `:CURSor:X1 <s>`<br>`:CURSor:X1? [MIN\|MAX\|DEF]` | `<s>` | First time cursor relative to the trigger. Range: -1000000 s to 1000000 s. |
| `:CURSor:X2 <s>`<br>`:CURSor:X2? [MIN\|MAX\|DEF]` | `<s>` | Second time cursor. Range: -1000000 s to 1000000 s. |
| `:CURSor:Y1 <level>`<br>`:CURSor:Y1? [MIN\|MAX\|DEF]` | `<level>` | First level cursor. Range: -1 TV to 1 TV. |
| `:CURSor:Y2 <level>`<br>`:CURSor:Y2? [MIN\|MAX\|DEF]` | `<level>` | Second level cursor. Range: -1 TV to 1 TV. |
| `:CURSor:XDELta?` | `<s>` | X2 - X1. |
| `:CURSor:YDELta?` | `<units>` | Y2 - Y1. |
| `:CURSor:FREQuency?` | `<Hz>` | 1 / (X2 - X1). |

## Display

| Command | Answer | Meaning |
|---|---|---|
| `:DISPlay:INTERPolation SINC\|LINear\|STEP\|DOTS`<br>`:DISPlay:INTERPolation?` | `SINC\|LIN\|STEP\|DOTS` | How samples are connected. |
| `:DISPlay:DOTS ON\|OFF`<br>`:DISPlay:DOTS?` | `1\|0` | Mark every sample. |
| `:DISPlay:PERSistence[:MODE] OFF\|PHOSphor\|INFinite`<br>`:DISPlay:PERSistence[:MODE]?` | `OFF\|PHOS\|INF` | Persistence of old traces. |
| `:DISPlay:PERSistence:TIME <s>`<br>`:DISPlay:PERSistence:TIME? [MIN\|MAX\|DEF]` | `<s>` | Time in which old traces fade. Range: 10 ms to 3600 s. |
| `:DISPlay:PALette heat\|viridis\|spectral\|green\|amber\|gray`<br>`:DISPlay:PALette?` | `heat\|viridis\|spectral\|green\|amber\|gray` | Colours of the persistence. |
| `:DISPlay:INTensity <percent>`<br>`:DISPlay:INTensity? [MIN\|MAX\|DEF]` | `<percent>` | Brightness of the traces. Range: 0 % to 100 %. |
| `:DISPlay:LINE:WIDTh <pixels>`<br>`:DISPlay:LINE:WIDTh? [MIN\|MAX\|DEF]` | `<pixels>` | Width of the traces. Range: 0.5 to 10. |
| `:DISPlay:ANTialias ON\|OFF`<br>`:DISPlay:ANTialias?` | `1\|0` | Smooth lines. |
| `:DISPlay:GRID FULL\|HALF\|CROSs\|NONE`<br>`:DISPlay:GRID?` | `FULL\|HALF\|CROS\|NONE` | Style of the grid. |
| `:DISPlay:GRID:INTensity <percent>`<br>`:DISPlay:GRID:INTensity? [MIN\|MAX\|DEF]` | `<percent>` | Brightness of the grid. Range: 0 % to 100 %. |
| `:DISPlay:THEMe dark\|light\|contrast\|print`<br>`:DISPlay:THEMe?` | `dark\|light\|contrast\|print` | Colours of the program. |
| `:DISPlay:MEASurements ON\|OFF`<br>`:DISPlay:MEASurements?` | `1\|0` | Measurements on the screen. |
| `:DISPlay:TMARker ON\|OFF`<br>`:DISPlay:TMARker?` | `1\|0` | Trigger markers on the screen. |
| `:DISPlay:XY[:STATe] ON\|OFF`<br>`:DISPlay:XY[:STATe]?` | `1\|0` | XY mode. |
| `:DISPlay:XY:XSOurce CH<n>\|MATH<n>\|REF<n>`<br>`:DISPlay:XY:XSOurce?` | `CH<n>\|MATH<n>\|REF<n>` | Horizontal trace of the XY mode. |
| `:DISPlay:XY:YSOurce CH<n>\|MATH<n>\|REF<n>`<br>`:DISPlay:XY:YSOurce?` | `CH<n>\|MATH<n>\|REF<n>` | Vertical trace of the XY mode. |
| `:DISPlay:XY:COMPonent[:STATe] ON\|OFF`<br>`:DISPlay:XY:COMPonent[:STATe]?` | `1\|0` | Component test: the vertical trace is the voltage across a series resistor and is shown as a current. |
| `:DISPlay:XY:COMPonent:RESistance <ohm>`<br>`:DISPlay:XY:COMPonent:RESistance? [MIN\|MAX\|DEF]` | `<ohm>` | Series resistor of the component test. Range: 1 mohm to 1 Gohm. |
| `:DISPlay:XY:COMPonent:CIRCuit LOW\|HIGH\|DIRect`<br>`:DISPlay:XY:COMPonent:CIRCuit?` | `LOW\|HIGH\|DIR` | Where the resistor sits: to ground, to the source, or the vertical trace is its voltage drop. |
| `:{HCOPy\|DISPlay}:DATA?` | `<block with a PNG file>` | Picture of the screen. Needs the program window. |

## Reference traces

`<n>` is 1 to 4.

| Command | Answer | Meaning |
|---|---|---|
| `:REFerence<n>:SAVE <source>` |  | Keep a copy of a trace as reference. |
| `:REFerence<n>:CLEar` |  | Delete the reference. |
| `:REFerence<n>:VALid?` | `0\|1` | Is there a reference? |
| `:REFerence<n>[:DISPlay] ON\|OFF`<br>`:REFerence<n>[:DISPlay]?` | `1\|0` | Show the reference. |
| `:REFerence<n>:SCALe <units>\|AUTO`<br>`:REFerence<n>:SCALe? [MIN\|MAX\|DEF]` | `<units>` | Units per division; 0 = AUTO = as recorded. Range: 1e-15 to 1e+15. |
| `:REFerence<n>:POSition <div>`<br>`:REFerence<n>:POSition? [MIN\|MAX\|DEF]` | `<div>` | Position of the zero line in divisions. Range: -100 div to 100 div. |
| `:REFerence<n>:SKEW <s>`<br>`:REFerence<n>:SKEW? [MIN\|MAX\|DEF]` | `<s>` | Shift in time. Range: -1000000 s to 1000000 s. |
| `:REFerence<n>:LABel <string>`<br>`:REFerence<n>:LABel?` | `<string>` | Name shown at the trace. |

## Power, jitter and frequency response

The queries evaluate the newest record with these settings and answer in JSON, except for the frequency response.

| Command | Answer | Meaning |
|---|---|---|
| `:POWer:VOLTage CH<n>\|MATH<n>\|REF<n>`<br>`:POWer:VOLTage?` | `CH<n>\|MATH<n>\|REF<n>` | Voltage trace. |
| `:POWer:CURRent CH<n>\|MATH<n>\|REF<n>`<br>`:POWer:CURRent?` | `CH<n>\|MATH<n>\|REF<n>` | Current trace. |
| `:POWer:FREQuency <Hz>\|AUTO`<br>`:POWer:FREQuency? [MIN\|MAX\|DEF]` | `<Hz>` | Fundamental; 0 = AUTO. Set it for PWM-driven loads. Range: 10 mHz to 1 MHz. |
| `:POWer:CLASs A\|B\|C\|D\|NONE`<br>`:POWer:CLASs?` | `A\|B\|C\|D\|NONE` | Class of the IEC 61000-3-2 limits. |
| `:POWer:RATed <W>`<br>`:POWer:RATed? [MIN\|MAX\|DEF]` | `<W>` | Rated power for class C and D. Range: 0 W to 1 MW. |
| `:POWer:RDSon <ohm>`<br>`:POWer:RDSon? [MIN\|MAX\|DEF]` | `<ohm>` | On-resistance of a switch for its conduction loss. Range: 0 ohm to 1 Mohm. |
| `:POWer:DATA?` | `<JSON>` | Active, apparent and reactive power, power factor, harmonics and more. |
| `:JITTer:SOURce CH<n>\|MATH<n>\|REF<n>`<br>`:JITTer:SOURce?` | `CH<n>\|MATH<n>\|REF<n>` | Trace to examine. |
| `:JITTer:TYPE TIE\|PERiod\|CYCLe\|HALF\|EYE`<br>`:JITTer:TYPE?` | `TIE\|PER\|CYCL\|HALF\|EYE` | Time interval error, period, cycle to cycle, half period, eye diagram. |
| `:JITTer:INTerval <s>\|AUTO`<br>`:JITTer:INTerval? [MIN\|MAX\|DEF]` | `<s>` | Unit interval; 0 = AUTO = from the edges. Range: 1 ns to 1000 s. |
| `:JITTer:LOOP <Hz>\|OFF`<br>`:JITTer:LOOP? [MIN\|MAX\|DEF]` | `<Hz>` | Loop bandwidth of the ideal clock; it follows slower changes. 0 = OFF = constant frequency. Range: 1 mHz to 1 MHz. |
| `:JITTer:EYE:MASK[:STATe] ON\|OFF`<br>`:JITTer:EYE:MASK[:STATe]?` | `1\|0` | Count the samples inside a hexagon in the middle of the eye. |
| `:JITTer:EYE:MASK:WIDTh <percent>`<br>`:JITTer:EYE:MASK:WIDTh? [MIN\|MAX\|DEF]` | `<percent>` | Width of the hexagon in percent of the unit interval. Range: 5 % to 100 %. |
| `:JITTer:EYE:MASK:HEIGht <percent>`<br>`:JITTer:EYE:MASK:HEIGht? [MIN\|MAX\|DEF]` | `<percent>` | Height of the hexagon in percent of the amplitude. Range: 5 % to 100 %. |
| `:JITTer:DATA?` | `<JSON>` | Mean, RMS and peak-to-peak jitter, or the figures of the eye. |
| `:BODE:REFerence CH<n>\|MATH<n>\|REF<n>`<br>`:BODE:REFerence?` | `CH<n>\|MATH<n>\|REF<n>` | Input of the device under test. |
| `:BODE:OUTPut CH<n>\|MATH<n>\|REF<n>`<br>`:BODE:OUTPut?` | `CH<n>\|MATH<n>\|REF<n>` | Output of the device under test. |
| `:BODE:MEASure? <Hz>` | `<Hz>,<dB>,<degrees>` | Gain and phase of the newest record at one frequency. |
| `:BODE:STARt <Hz>`<br>`:BODE:STARt? [MIN\|MAX\|DEF]` | `<Hz>` | First frequency of a sweep (program window). Range: 1 mHz to 24 MHz. |
| `:BODE:STOP <Hz>`<br>`:BODE:STOP? [MIN\|MAX\|DEF]` | `<Hz>` | Last frequency of a sweep. Range: 1 mHz to 24 MHz. |
| `:BODE:POINts <n>`<br>`:BODE:POINts? [MIN\|MAX\|DEF]` | `<n>` | Points of a sweep. Range: 2 to 2000. |
| `:BODE:SPACing LOGarithmic\|LINear`<br>`:BODE:SPACing?` | `LOG\|LIN` | Spacing of the points. |
| `:BODE:AMPLitude <percent>`<br>`:BODE:AMPLitude? [MIN\|MAX\|DEF]` | `<percent>` | Level of the sound card. Range: 0 % to 100 %. |
| `:BODE:DEVice <string>`<br>`:BODE:DEVice?` | `<string>` | Sound card, empty = system default. |
| `:BODE:EXTernal ON\|OFF`<br>`:BODE:EXTernal?` | `1\|0` | An external generator supplies the signal. |

## Device and calibration output

| Command | Answer | Meaning |
|---|---|---|
| `:DEVice:INFO?` | `<JSON>` | Model, serial number, firmware and source of the calibration; null without device. |
| `:DEVice:CATalog?` | `<JSON>` | All attached oscilloscopes and the demo device. |
| `:DEVice:CONNect AUTO\|DEMO\|"<serial>"` |  | Connect the first oscilloscope, one with a serial number, or the demo device. Takes about two seconds after plugging in. |
| `:DEVice:LINK?` | `<number>` | Received divided by expected samples; 1 = nothing lost, 0 = unknown. |
| `:DEVice:ACMod ON\|OFF`<br>`:DEVice:ACMod?` | `1\|0` | The unit has the AC coupling modification. |
| `:DEVice:STReam AUTO\|CONTinuous\|BURSt`<br>`:DEVice:STReam?` | `AUTO\|CONT\|BURS` | How samples are fetched. |
| `:DEVice:EXPerimental ON\|OFF`<br>`:DEVice:EXPerimental?` | `1\|0` | Allow 48 MS/s in short blocks. |
| `:DEVice:TRANsfer:SIZE <n>\|AUTO`<br>`:DEVice:TRANsfer:SIZE? [MIN\|MAX\|DEF]` | `<n>` | Bytes per USB transfer; 0 = AUTO. Range: 512 to 16777216. |
| `:DEVice:TRANsfer:COUNt <n>\|AUTO`<br>`:DEVice:TRANsfer:COUNt? [MIN\|MAX\|DEF]` | `<n>` | Queued USB transfers; 0 = AUTO. Range: 1 to 256. |
| `:CALibration:OUTPut:FREQuency <Hz>`<br>`:CALibration:OUTPut:FREQuency? [MIN\|MAX\|DEF]` | `<Hz>` | Wanted frequency of the probe compensation output. Range: 32 Hz to 100 kHz. |
| `:CALibration:OUTPut:FREQuency:ACTual?` | `<Hz>` | Frequency that the output really has. |

## Demo device

Error -241 if a real oscilloscope is connected.

| Command | Answer | Meaning |
|---|---|---|
| `:DEMO:SCENario <name>` |  | Load signals and a matching set-up, then run. |
| `:DEMO:SCENario:CATalog?` | `<string>,...` | All scenarios. |
| `:DEMO:SIGNal<n> <signal>[,<name>=<value>...]`<br>`:DEMO:SIGNal<n>?` | `<JSON>` | Connect a signal to a channel, e.g. `:DEMO:SIGNal1 sine,frequency=2kHz,amplitude=1V`. |
| `:DEMO:PAIR <signal pair>[,<name>=<value>...]` |  | Connect a pair of signals to both channels. |
| `:DEMO:CATalog?` | `<JSON>` | All signals and pairs with their parameters. |

## System

| Command | Answer | Meaning |
|---|---|---|
| `:SYSTem:ERRor[:NEXT]?` | `<code>,"<text>"` | Oldest entry of the error queue. Read until it says `0,"No error"`. |
| `:SYSTem:ERRor:COUNt?` | `<n>` | Entries in the error queue. |
| `:SYSTem:VERSion?` | `1999.0` | Version of the SCPI rules. |
| `:SYSTem:HELP:HEADers?` | `<block with one header per line>` | All commands. |
| `:SYSTem:PRESet` |  | Same as `*RST`. |
| `:SYSTem:SETTings <JSON string or block>`<br>`:SYSTem:SETTings?` | `<JSON>` | All settings, or a part of them, as JSON, e.g. `'{"trigger": {"level": 1.5}}'`. What is left out stays as it is; a list of measurements or decoders and the options of a protocol are replaced as a whole. If a name or a value is wrong, nothing is changed and the error queue says what it is. |
| `:SETTing "<path>",<value>`<br>`:SETTing? ["<path>"]` | `<value> or <JSON>` | Any setting by its path, for what has no command of its own, e.g. `SETTing "trigger.level",1.5`. The paths are those of the script API; that of a group takes JSON as above. Without path the query returns everything. |
| `:PRESet:LOAD <name>` |  | Apply a preset. |
| `:PRESet:SAVE <name>` |  | Store the present settings as a preset; replaces one of the same name. |
| `:PRESet:CATalog?` | `<string>,...` | All presets. |

## Kinds of measurements

`:MEASure:<kind>? [<source>[,<source2>]]`. The source is CH1 unless given. Two-channel measurements compare it with `<source2>`, or with the other channel.

| Kind | Also | Unit | Meaning |
|---|---|---|---|
| `VPP` |  | V | Peak-peak: Maximum minus minimum. |
| `VMAX` |  | V | Maximum: Highest value. |
| `VMIN` |  | V | Minimum: Lowest value. |
| `VPEAK` |  | V | Peak: Largest distance from zero. |
| `VTOP` |  | V | Top: Most frequent value of the upper half (high state); the maximum if there is none. |
| `VBASE` |  | V | Base: Most frequent value of the lower half (low state); the minimum if there is none. |
| `VMID` |  | V | Middle: Half way between base and top. |
| `VAMP` |  | V | Amplitude: Top minus base. |
| `VAVG` | `VAVerage` | V | Mean: Mean of the whole record. |
| `VRECT` |  | V | Rectified mean: Mean of the absolute value. |
| `VRMS` |  | V | RMS: Root mean square of the whole record, DC included. |
| `VRMS_AC` |  | V | AC RMS: Root mean square after removing the mean (standard deviation). |
| `CYCLE_MEAN` |  | V | Cycle mean: Mean over whole cycles. |
| `CYCLE_RMS` |  | V | Cycle RMS: RMS over whole cycles, DC included. |
| `CYCLE_RMS_AC` |  | V | Cycle AC RMS: RMS over whole cycles without the mean. |
| `OVERSHOOT_POS` | `OVERshoot` | % | Overshoot +: (Maximum - top) / amplitude. |
| `OVERSHOOT_NEG` |  | % | Overshoot -: (Base - minimum) / amplitude. |
| `PRESHOOT_POS` | `PREShoot` | % | Preshoot +: Dip below base just before rising edges / amplitude. |
| `PRESHOOT_NEG` |  | % | Preshoot -: Peak above top just before falling edges / amplitude. |
| `CREST_FACTOR` |  |  | Crest factor: Peak / RMS. |
| `FORM_FACTOR` |  |  | Form factor: RMS / rectified mean. |
| `RIPPLE` |  | % | Ripple: AC RMS / DC mean; needs a DC part of at least 1 % of peak-peak. |
| `RIPPLE_PP` |  | % | Ripple p-p: Peak-peak / DC mean; needs a DC part of at least 1 % of peak-peak. |
| `DBV` |  | dBV | Level dBV: RMS relative to 1 V. |
| `DBU` |  | dBu | Level dBu: RMS relative to 0.7746 V. |
| `DBM` |  | dBm | Level dBm: Power in 50 ohm relative to 1 mW. |
| `POWER` |  | W | Power in 50 ohm: RMS squared / 50 ohm. |
| `PERIOD` | `PERiod` | s | Period: Mean period of all whole cycles; gaps between bursts are left out. |
| `FREQ` | `FREQuency` | Hz | Frequency: Reciprocal of the mean period. |
| `RISE_TIME` | `RISetime` | s | Rise time: Mean time of rising edges between the lower and upper threshold (10 % and 90 %). |
| `FALL_TIME` | `FALLtime` | s | Fall time: Mean time of falling edges between the upper and lower threshold (90 % and 10 %). |
| `RISE_TIME_20_80` |  | s | Rise time 20-80 %: Mean time of rising edges from 20 % to 80 %. |
| `FALL_TIME_20_80` |  | s | Fall time 80-20 %: Mean time of falling edges from 80 % to 20 %. |
| `WIDTH_POS` | `PWIDth` | s | Width +: Mean width of complete positive pulses. |
| `WIDTH_NEG` | `NWIDth` | s | Width -: Mean width of complete negative pulses. |
| `DUTY_POS` | `PDUTy` | % | Duty +: High time / period over whole cycles. |
| `DUTY_NEG` | `NDUTy` | % | Duty -: Low time / period over whole cycles. |
| `BURST_WIDTH` |  | s | Burst width: First to last edge of a burst; bursts are separated by gaps of at least 2.5 periods. |
| `SLEW_RISE` |  | V/s | Slew rate +: Mean slope of rising edges between the thresholds. |
| `SLEW_FALL` |  | V/s | Slew rate -: Mean slope of falling edges between the thresholds (negative). |
| `TIME_MAX` |  | s | Time of maximum: Time of the first maximum relative to the trigger. |
| `TIME_MIN` |  | s | Time of minimum: Time of the first minimum relative to the trigger. |
| `TIME_EDGE` |  | s | Time of first edge: Time of the first 50 % crossing relative to the trigger. |
| `PERIOD_MIN` |  | s | Shortest period: Shortest single period. |
| `PERIOD_MAX` |  | s | Longest period: Longest single period. |
| `PULSE_RATE` |  | Hz | Pulse rate: Rising edges per second of record; also for irregular pulses. |
| `SETTLING_TIME` |  | s | Settling time +: From a rising edge until the signal stays within 5 % of the amplitude around top. |
| `SETTLING_TIME_FALL` |  | s | Settling time -: From a falling edge until the signal stays within 5 % of the amplitude around base. |
| `AREA` |  | Vs | Area: Integral over the record; parts below zero count negative. |
| `AREA_AC` |  | Vs | AC area: Area between the waveform and its mean, always positive. |
| `AREA_POS` |  | Vs | Area above zero: Integral of the parts above zero. |
| `AREA_NEG` |  | Vs | Area below zero: Integral of the parts below zero (negative). |
| `CYCLE_AREA` |  | Vs | Cycle area: Mean integral over one cycle. |
| `EDGES_RISING` |  |  | Rising edges: Number of rising edges. |
| `EDGES_FALLING` |  |  | Falling edges: Number of falling edges. |
| `EDGES_TOTAL` |  |  | Edges: Number of edges of both directions. |
| `PULSES_POS` |  |  | Pulses +: Number of complete positive pulses. |
| `PULSES_NEG` |  |  | Pulses -: Number of complete negative pulses. |
| `CYCLES` |  |  | Whole cycles: Number of whole cycles used by the cycle measurements. |
| `DELAY_RR` | `DELay` | s | Delay rise to rise: Mean delay from rising edges of source 1 to the nearest rising edges of source 2; positive if source 2 is later. |
| `DELAY_FF` |  | s | Delay fall to fall: Mean delay from falling edges of source 1 to the nearest falling edges of source 2; positive if source 2 is later. |
| `DELAY_RF` |  | s | Delay rise to fall: Mean delay from rising edges of source 1 to the nearest falling edges of source 2; positive if source 2 is later. |
| `DELAY_FR` |  | s | Delay fall to rise: Mean delay from falling edges of source 1 to the nearest rising edges of source 2; positive if source 2 is later. |
| `DELAY_CORR` |  | s | Delay (correlation): Shift that makes the two waveforms most alike; positive if source 2 is later. |
| `PHASE_RR` | `PHASe` | ° | Phase (edges): Phase of source 2 against source 1 from rising edges; negative if source 2 lags. |
| `PHASE_FFT` |  | ° | Phase (fundamental): Phase of source 2 against source 1 at the fundamental of source 1; negative if source 2 lags. |
| `RATIO` |  | dB | Gain: AC RMS of source 2 / AC RMS of source 1 in dB. |
| `RATIO_LINEAR` |  |  | Gain factor: AC RMS of source 2 / AC RMS of source 1. |
| `COHERENCE` |  |  | Coherence: 0 ... 1: how much of source 2 follows source 1 at the fundamental. |
| `SETUP_TIME` |  | s | Setup time (rising clock): Shortest time from an edge of the data (source 1) to the next rising clock edge (source 2). |
| `HOLD_TIME` |  | s | Hold time (rising clock): Shortest time from a rising clock edge (source 2) to the next edge of the data (source 1). |
| `SETUP_TIME_FALL` |  | s | Setup time (falling clock): Shortest time from an edge of the data (source 1) to the next falling clock edge (source 2). |
| `HOLD_TIME_FALL` |  | s | Hold time (falling clock): Shortest time from a falling clock edge (source 2) to the next edge of the data (source 1). |
| `PERIOD_JITTER` |  | s | Period jitter: Standard deviation of the single periods. |
| `CYCLE_JITTER` |  | s | Cycle-cycle jitter: RMS change from one period to the next. |
| `WIDTH_JITTER` |  | s | Width jitter: Standard deviation of the positive pulse widths. |
| `BIT_RATE` |  | bit/s | Bit rate: Reciprocal of the unit interval of a data signal; a clock shows twice its frequency. |
| `THD` |  | % | THD: RMS of harmonics 2 to 10 / RMS of the fundamental. |
| `THDN` |  | % | THD+N: RMS of everything except the fundamental / RMS of the fundamental. |

## Protocols

| Protocol | Lines | Options (default) | Trigger events |
|---|---|---|---|
| `can` CAN / CAN FD | `can` | `bitrate` (0.0), `polarity` (auto: auto, RX/TX, CAN_L, CAN_H, differential), `data_bitrate` (0.0), `sample_point` (80.0), `data_sample_point` (80.0), `bits` (auto: auto, on, off) | `sof`, `id`, `data`, `frame`, `remote`, `ack`, `no_ack`, `crc_error`, `stuff_error`, `form_error`, `error_frame`, `overload` |
| `dali` DALI (IEC 62386) | `data` | `polarity` (Automatic: Automatic, High, Low), `half_bit_us` (0.0), `check_twice` (True) | `address`, `command`, `level`, `reply`, `frame`, `error` |
| `dcc` DCC (NMRA) | `data` | `speed_steps` (28: 14, 28), `preamble` (10), `service_mode` (False), `strict` (False) | `address`, `speed`, `function`, `accessory`, `cv`, `frame`, `error` |
| `dmx512` DMX512 / RDM | `dmx` | `inverted` (False), `values` (dec: dec, hex, percent), `bits` (auto: auto, on, off) | `break`, `start_code`, `slot`, `frame`, `timing_error`, `frame_error`, `checksum_error` |
| `i2c` I²C / SMBus | `scl`, `sda` | `address_format` (7-bit: 7-bit, 8-bit), `format` (hex: ascii, hex, dec, bin), `stretch` (False), `bits` (auto: auto, on, off) | `start`, `restart`, `stop`, `address`, `data`, `ack`, `nack`, `transfer`, `bus_error` |
| `i2s` I²S audio | `sck`, `sd`, `ws` (optional) | `format` (I2S (Philips): I2S (Philips), Left justified, Right justified), `word_bits` (0), `slot` (0), `offset` (-1), `edge` (Rising edge: Rising edge, Falling edge), `ws_invert` (False), `number_format` (Signed: Signed, Hexadecimal, Volume (dBFS)), `bits` (auto: auto, on, off) | `data`, `left`, `right`, `error` |
| `ir_nec` Infrared NEC | `data` | `polarity` (Automatic: Automatic, Active low, Active high), `leader` (NEC (9 ms): NEC (9 ms), Samsung (4.5 ms)), `unit_us` (0.0), `check` (True) | `command`, `address`, `frame`, `repeat`, `error` |
| `ir_rc5` Infrared RC-5 | `data` | `polarity` (Automatic: Automatic, Active low, Active high), `half_bit_us` (0.0), `names` (True) | `command`, `address`, `frame`, `error` |
| `lin` LIN | `lin` | `baud` (0.0), `checksum` (auto: auto, classic, enhanced), `length` (0), `format` (hex: ascii, hex, dec, bin), `bits` (auto: auto, on, off) | `break`, `id`, `data`, `frame`, `sync_error`, `parity_error`, `checksum_error`, `no_response`, `wakeup`, `frame_error` |
| `manchester` Manchester / biphase | `data` | `code` (IEEE 802.3: IEEE 802.3, G.E. Thomas, Biphase mark, Biphase space, Differential), `bitrate` (0.0), `tolerance` (25.0), `word_bits` (8), `order` (MSB first: MSB first, LSB first), `sync` (empty), `skip` (0), `frame_words` (0), `bits` (auto: auto, on, off) | `data`, `sync`, `frame`, `error` |
| `midi` MIDI | `midi` | `inverted` (False), `middle_c` (C4: C3, C4, C5), `bits` (auto: auto, on, off) | `note_on`, `note_off`, `control_change`, `program_change`, `pitch_bend`, `poly_pressure`, `channel_pressure`, `sysex`, `system_common`, `realtime`, `status`, `frame_error`, `protocol_error` |
| `modbus` Modbus RTU | `bus`, `rx` (optional) | `baud` (0.0), `parity` (auto: auto, none, even, odd), `stop_bits` (1.0: 1.0, 2.0), `inverted` (False), `gap` (3.5), `bits` (auto: auto, on, off) | `address`, `function`, `frame`, `register`, `value`, `exception`, `crc_error`, `short_frame`, `parity_error`, `frame_error` |
| `onewire` 1-Wire | `dq` | `speed` (auto: auto, standard, overdrive), `format` (hex: ascii, hex, dec, bin), `bits` (auto: auto, on, off) | `reset`, `presence`, `no_presence`, `rom_command`, `rom`, `function`, `data`, `crc_error`, `transfer` |
| `parallel2` Two-line state | `d0`, `d1` | `min_us` (0.0), `names` (empty), `invert` (False), `show_glitches` (True) | `state`, `glitch` |
| `ps2` PS/2 | `clk`, `data` | `device` (Keyboard: Keyboard, Mouse, Bytes only) | `data`, `command`, `key`, `release`, `error` |
| `pwm` PWM | `data` | `mode` (Duty cycle: Duty cycle, Servo), `polarity` (High: High, Low), `group` (1), `servo_min_us` (1000.0), `servo_max_us` (2000.0), `servo_min_deg` (0.0), `servo_max_deg` (180.0) | `duty`, `servo`, `static`, `error` |
| `quadrature` Quadrature encoder | `a`, `b` | `mode` (x4: x1, x2, x4), `lines_per_rev` (0), `invert` (False), `pause_ms` (100.0) | `position`, `forward`, `reverse`, `error` |
| `sent` SENT (SAE J2716) | `data` | `tick_us` (0.0), `nibbles` (0), `crc` (Automatic: Automatic, Recommended (2010), Legacy (2008), With status nibble (TLE4998), Do not check), `serial` (Automatic: Automatic, Short, Enhanced, Off), `signal2_reversed` (True), `invert` (False) | `data`, `status`, `serial`, `error` |
| `spi` SPI | `clk`, `mosi` (optional), `miso` (optional), `cs` (optional) | `mode` (0: 0, 1, 2, 3), `bit_order` (msb: msb, lsb), `word_size` (8), `cs_active` (low: low, high), `timeout` (0.0), `format` (hex: ascii, hex, dec, bin), `bits` (auto: auto, on, off) | `data`, `frame`, `incomplete` |
| `uart` UART / RS-232 / RS-485 | `tx` (optional), `rx` (optional) | `baud` (0.0), `data_bits` (8: 5, 6, 7, 8, 9), `parity` (none: none, even, odd, mark, space), `stop_bits` (1.0: 1.0, 1.5, 2.0), `bit_order` (lsb: lsb, msb), `inverted` (False), `format` (ascii: ascii, hex, dec, bin), `packet_gap` (3.0), `bits` (auto: auto, on, off) | `start`, `data`, `packet`, `parity_error`, `frame_error`, `break` |
| `ws2812` WS2812 / SK6812 LEDs | `data` | `order` (GRB: GRB, RGB, BRG, BGR, GBR, RBG, GRBW, RGBW, WRGB), `reset_us` (50.0), `threshold_ns` (0.0), `invert` (False), `bits` (auto: auto, on, off) | `data`, `reset`, `frame`, `error` |

## Errors

| Code | Meaning |
|---|---|
| 0 | No error |
| -101 | Invalid character |
| -102 | Syntax error |
| -104 | Data type error |
| -108 | Parameter not allowed |
| -109 | Missing parameter |
| -113 | Undefined header |
| -114 | Header suffix out of range |
| -131 | Invalid suffix |
| -151 | Invalid string data |
| -161 | Invalid block data |
| -200 | Execution error |
| -221 | Settings conflict |
| -222 | Data out of range |
| -224 | Illegal parameter value |
| -230 | Data corrupt or stale |
| -241 | Hardware missing |
| -300 | Device-specific error |
| -310 | System error |
| -350 | Queue overflow |
| -363 | Input buffer overrun |
| -410 | Query INTERRUPTED |

## Example with a plain socket

```python
import socket
import struct

with socket.create_connection(("127.0.0.1", 5025), timeout=10) as connection:
    stream = connection.makefile("rwb")

    def write(text):
        stream.write(text.encode() + b"\n")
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
