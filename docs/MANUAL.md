# Scope Studio 6022 user manual

This manual describes the whole program. Inside the program, press **F1** to open it. The Help buttons of the windows
open the matching chapter.

If you are in a hurry, read [Safety](#safety), [Connecting the scope](#connecting-the-scope) and
[First measurement](#first-measurement).

You can try everything without hardware: choose *Tools > Demo mode*. The demo device behaves like the scope, with
its noise, its 8 bits and its limits. Names in italics with arrows, like *Tools > Demo signals > Serial buses > CAN bus*,
are menu paths.

## Safety

> **Never connect the scope to mains voltage.** The metal of the BNC sockets and the ground clips are connected to the
> ground of the PC, and through it to protective earth. A clip on a live part makes a short circuit through your PC.
> It can kill you, and it destroys the equipment.

**Limits of the inputs**

| Where | Measurable | Damage above |
|---|---|---|
| At the socket, probe ×1 | ±5 V | ±35 V |
| At the tip of a ×10 probe | ±50 V | see the rating of the probe |
| At the tip of a ×100 probe | ±500 V | see the rating of the probe |

- Everything above the measurable range is cut off. The program shows it as *CLIP*.
- The ±35 V are the absolute maximum that the OpenHantek project gives for this scope. Stay well below.
- Switch a ×1/×10 probe to ×10 before you touch an unknown voltage. In position ×1 there is no protection.

**Ground**

- Clip the ground only to parts that really are at ground. In a device with its own earth connection, the clip shorts
  whatever it touches to earth.
- Both ground clips are connected to each other. Never put them on different potentials.
- A laptop on battery and without any other cable floats. That is no protection: all metal parts of the laptop then
  carry the voltage that the clip touches.
- For mains, switching power supplies and motor drives use an **isolated differential probe** and a current clamp.
  Set the attenuation of the probe in the channel section.
- To measure between two points that are not at ground without such a probe, use both channels with two probes, leave
  the ground clips off or put both on the common ground, and show *CH1 - CH2* with a [math channel](#math). Each point
  still has to stay within the limits above.

## Installation and driver

### Installing

You need Windows 10 (version 1809 or later) or Windows 11, 64 bit, and a USB 2.0 or 3.0 port.

1. Start `ScopeStudio6022-…-setup.exe`. Windows SmartScreen may say *Windows protected your PC*, because the setup
   program is not signed with a purchased certificate. Compare its SHA-256 sum with the one on the download page if you
   want to be sure, then choose *More info > Run anyway*.
2. Leave the task *Set up the USB driver* ticked, unless you want to assign the driver by hand.
3. Connect the scope and start the program.

The setup needs administrator rights for the program folder and for the driver. `/VERYSILENT` installs without
questions, `/MERGETASKS="!driver"` leaves the driver step out.

**Portable version.** Unpack the ZIP file into a folder where you may write and start `ScopeStudio6022.exe`. Settings,
calibration and recordings go into the folder `data` beside the program, nothing into your user profile. If this folder
cannot be written, for example on a write-protected stick, the program uses your user profile on this PC instead and says
so in the status bar at the start. The driver has to be set up once on every PC, from *Help > USB driver assistant*.

**Removing.** Uninstall the program in the Windows settings. This removes the driver and its certificate as well. Your
files and settings stay. If you uninstall with `/VERYSILENT`, a pin on the taskbar stays too; remove it by hand.

### What the driver step does

The scope needs no driver from Hantek. The program uses **WinUSB**, which is part of Windows. Windows only has to be
told to use it for the scope:

1. A small description file (INF) for the scope is added to Windows. It contains no program code.
2. Windows accepts such a file only with a signature. The step therefore creates a certificate on your PC, trusts it,
   signs this one file and destroys the private key. Nobody can sign anything with it afterwards.
3. WinUSB is assigned to both USB identities of the scope: `04B4:6022` after plugging it in and `04B5:6022` once its
   firmware runs.

If you start the step from *Help > USB driver assistant*, the program releases the scope first and connects it again
afterwards. The page has a log. It is the file `driver-setup.log` in the folder `driver` of the program, or, if that
folder cannot be written, `%windir%\Logs\ScopeStudio6022-driver-setup.log`.

**Undoing it:** *Help > USB driver assistant > Remove driver*, or uninstall the program. Unplug the scope and plug it
in again: Windows then uses another matching driver, for example the one from Hantek if it is installed.

While WinUSB is assigned, the original program from Hantek cannot find the scope. OpenHantek6022 can: it uses WinUSB
too.

### Assigning the driver by hand

Use one of these ways in companies that forbid own certificates, or if you do not want the automatic step. On Windows
for ARM only the way with the Device Manager is left: Windows accepts only drivers there that Microsoft has signed, so the
button *Set up the USB driver* is disabled. The driver assistant shows the same instructions.

**With Zadig** ([zadig.akeo.ie](https://zadig.akeo.ie)):

1. Plug in the scope and start Zadig. Choose *Options > List All Devices*.
2. Select the entry with the USB ID **04B4 6022**. Never select a device with another ID: a keyboard or a disk stops
   working with this driver.
3. Choose **WinUSB** and press *Install Driver* or *Replace Driver*.
4. Connect the scope in the program. It loads the firmware, and the scope appears with a second ID.
5. Do the same for the ID **04B5 6022**, then connect again.

**With the Device Manager:**

1. Find the scope, often under *Other devices*. Right-click it, choose *Update driver*, *Browse my computer for
   drivers*, *Let me pick from a list of available drivers*.
2. Choose *Universal Serial Bus devices*, then *WinUsb Device*, and confirm the warning.
3. Connect the scope in the program so that the firmware is loaded, and repeat this for the second entry.

Windows remembers this for one USB port. Repeat it if you use another port.

### Connecting the scope

At the first start a window with the safety rules asks how you want to begin: *Connect the scope*, *Demo mode* or *Set
up the driver*. It closes when the scope is connected. You find it again under *Help > Safety notice*.

Plug the scope into a USB port of the PC itself, with the original cable. The program looks for it every two seconds
and connects by itself. After power-up the scope has no firmware; the program loads it, which takes about two seconds.
The first time on a PC, or on another USB port, Windows can need up to a minute more to set up the second identity. The
program says so after five seconds. Leave the scope plugged in, or press *Demo mode* meanwhile.

If something is missing, a banner above the waveform says what it is and offers the button that helps. *Tools > Connect
or change scope* opens the device window:

- **Devices** lists every scope with its state and an explanation. With several scopes, the one used last is preferred;
  they are told apart by their serial numbers.
- **Details** shows USB IDs, firmware, driver, transfer rate and link quality. *Copy report* puts everything on the
  clipboard, for a bug report.
- **USB driver** is the driver assistant.

| State in the list | Meaning |
|---|---|
| Ready | The firmware runs, or is loaded on connecting |
| Ready (firmware of another program is replaced) | Normal after using another program |
| In use by another program | Close OpenHantek or the program from Hantek |
| No USB driver | Set up the USB driver, see above |
| Does not respond | Unplug the scope, plug it in again, try another port or cable |
| Unknown chip | The memory of the scope has lost its USB identity, see [Troubleshooting](#the-scope-is-not-found) |

The LED of the scope: blinking red means that the firmware runs and the scope waits, green means that it samples, off
means no power or no firmware.

**Unplugging.** If the cable is pulled, the program notices it within about a second, also while the scope is stopped. The
last waveform stays on the screen and can still be examined. Plug the scope in again and the program goes on with all
settings; *Run* or *Single* pressed in the meantime take effect then. *Stop waiting* in the banner ends the waiting.

**Using the scope with another program.** *Disconnect* in the device menu or window releases it. From then on the program
does not touch the USB port, not even when you unplug the scope and plug it in again, until you press *Connect* or *Run*
or choose a scope.

### First measurement

1. Put the probe on CH1. Slide its switch to **×10** and choose *Probe ×10* in the CH1 section.
2. Hold the tip to the test terminal of the scope (the square wave output) and clip the ground to the terminal beside
   it.
3. Press **Auto set** (Ctrl+A). You see a square wave of 1 kHz between 0 and 2 V.
4. If the corners are not square, start *Tools > Probe assistant* and follow [Probe compensation](#probe-compensation).
5. Turn a knob: put the pointer on it and use the mouse wheel, with Shift for fine steps. Or type a value like `200u`.
6. Press **Space** to stop. Drag the waveform sideways, zoom with the wheel. Space starts again.

## The window

| Part | What it does |
|---|---|
| Toolbar | Run/stop, single, force, auto set; files and screenshot; cursors, zoom, XY, persistence; the most used panels; state of the acquisition; device menu |
| Line of badges | Scale of every channel, time base, sample rate and record length, trigger. A click opens the controls. While the scope is stopped, or a file is shown, sample rate and length are those of the record on the screen; the tooltip has the values of the next run |
| Overview strip | The whole record. The frame shows the part on the screen; drag it or its edges |
| Screen | 10 × 8 divisions with traces, markers, cursors and decoded data |
| Zoom window | A magnified part of the record, below the screen |
| Controls (right) | Horizontal, CH1, CH2, Trigger, Acquisition, Display, Cursors. *More* shows seldom used settings |
| Panels (bottom) | Measurements, spectrum, decoder and so on, as tabs |
| Status bar | Notes at the left; input range and resolution, pictures and triggers per second, lost data, link quality and device at the right |

**Panels** can be moved, stacked as tabs, or detached with the small arrow in their title. *View > Reset layout* brings
everything back.

A panel works only while it is open and its tab is in front. This leaves the computing power to the waveform. Spectrum,
spectrogram, voltmeter and XY plot stand still behind another tab; the exceptions are named in the chapters of the panels.
Measurements, decoders, the mask test, a frequency sweep, the recorder and the measurement log go on. If several
panels are side by side, each one is updated less often.

### Mouse

| Where | Action | Effect |
|---|---|---|
| Screen | Wheel | Time base |
| Screen | Ctrl+wheel | Volts per division of the active trace |
| Screen | Shift+wheel, or horizontal wheel | Scroll through the record, while running too if it is longer than the screen |
| Screen | Drag the background | Running: move the trigger point. Stopped: move through the record |
| Screen | Double click on the background | Back to the trigger |
| Screen | Shift+drag | Mark a rectangle that opens in the zoom window |
| Screen | Click on a trace | Make it the active one |
| Screen | Right click | Menu: put level or cursor here, curve style, reference, copy image |
| Zero marker (left) | Drag, double click | Position; double click puts it into the centre |
| Trigger marker *T* | Drag, double click | Level (right) or trigger point (top); double click: 50 % or centre |
| Cursor | Drag, with Ctrl, with Shift | Move; snap to edges and levels; move both together |
| Cursor | Double click | Put both cursors into view |
| Decoded data | Double click | Zoom to this element |
| Zoom window | Wheel, Ctrl+wheel | Zoom in time, zoom vertically |
| Zoom window | Drag the background or the *T* marker | Move the zoom window along the record |
| Zoom window | Double click on the *T* marker | Centre the zoom window on the trigger |
| Knob | Wheel or drag, with Shift, double click | Change, fine steps, default value |

Number fields understand prefixes and units: `2.5m`, `10 kHz`, `3us`.

### Keyboard shortcuts

These are the original keys. *Help > Keyboard shortcuts* shows all commands and lets you change them. Plain keys do
nothing while you type into a field; **Esc** leaves the field.

| Key | Command |
|---|---|
| Space | Run or stop |
| Enter | Single record |
| T | Force a trigger |
| Ctrl+T | Trigger level to 50 % |
| Ctrl+H | Trigger point to the centre |
| Ctrl+A | Auto set |
| Left, Right | Faster, slower time base |
| Up, Down | More, fewer volts per division of the active channel |
| Shift+arrow keys | Fine steps |
| 1, 2 | Channel 1, 2 on or off |
| C, Z | Cursors, zoom window |
| F1 | Manual |
| F2 | Spectrum |
| F3 | Recorder |
| F4 | Mask test |
| F5 | Measurements |
| F6 | Decoder |
| F7 | XY |
| F8 | History |
| F9 | Persistence |
| F11 | Full screen, Esc returns |
| F12 | Screenshot |
| Ctrl+O, Ctrl+S | Open, save session |
| Ctrl+E, Ctrl+P | Export, PDF report |
| Ctrl+Shift+C | Copy a picture of the screen |
| Ctrl+Z, Ctrl+Y | Undo, redo a change of the settings |
| Ctrl+, | Preferences |
| Ctrl+Q | Exit |

### Undo

Every change of a setting can be taken back with Ctrl+Z, also a preset or auto set. The program keeps 100 steps.
Changes that follow each other quickly, like turning a knob, count as one.

- Moving a stopped record is not a step.
- A frequency sweep and the probe assistant put the settings back themselves. Their changes are no steps, and undo is
  disabled while they work.
- Demo signals have their own list of steps. The one of the scope is back when the scope is connected.

### Whose settings are in use

The settings that you made for your scope, such as probe, unit and trigger, are kept apart from those that come with
something else:

- **Demo signals** bring their own settings. Yours are put aside and come back when the scope is connected. They are also
  the ones that are saved. What you change in demo mode is lost, unless you save it as a [preset](#presets). Only changes in
  the Display section, except persistence, and of the device options are kept.
- **A file** (session, CSV, recording) is shown with settings that are stored in it or fit it. *Run*, *Single*, *Force* and
  *Auto set* return to the live signal with your settings; the status bar says so. To measure with the settings of the
  file instead, press *Run* and then Ctrl+Z, or save them as a preset while the file is open.
- A session **without a waveform** is a setup. Its settings are used at once.

## Running and triggering

The 6022BE has **no trigger circuit**. It sends a continuous stream of samples and the program searches it. This has
consequences:

- The time before the trigger is as good as the time after it. You can look back as far as the memory reaches.
- The trigger types are as versatile as on expensive scopes, because they are software.
- The trigger sees samples only. A pulse that falls between two samples does not exist for it.
- If the computer cannot keep up, parts of the stream are not searched. The status bar then says *PC busy*.

### Run control

| Command | Effect |
|---|---|
| Run/stop (Space) | Acquire continuously. After a stop you can move and zoom through everything that is in the memory: 4 million samples per channel at most, or a whole record if you have chosen a longer one |
| Single (Enter) | Wait for one trigger event, then stop. With averaging, envelope or segments: wait for a complete set |
| Force (T) | Take a record now. During a single average, it ends the average with the records collected so far |
| Auto set (Ctrl+A) | Looks at both inputs for a moment and chooses range, position, time base and an edge trigger. Channels without a signal are switched off. Probe, unit, name, filters, AC coupling and *Null* stay as they are |

Changing a setting while the scope is stopped computes the stored record again: volts per division, probe, filters, math
and decoders all work on old data, and new trigger settings move the trigger to the nearest event that fits them. Only
input range, sample rate and the number of channels need new data. The same happens while the scope waits for a trigger: the
record on the screen follows at once. Trigger settings, however, apply to the next record then.

**Moving a stopped record.** The screen can be moved to any place of it. Measurements with the gate *Screen* and exports of
the range *Screen* follow, and a session remembers the place. The next *Run*, *Single* or *Force* returns to the trigger.

**Trigger modes**

| Mode | Shows | Use it for |
|---|---|---|
| Auto | Records without an event too, after 100 ms (*More > Auto after*) | Getting an overview |
| Normal | Only records with an event | Rare events, bursts, serial data |
| Single | One record, then stops | One-off events such as switching on |
| Free | Records without looking for an event | XY, noise, spectrum |

The badge at the top right tells the state: *Trig'd*, *Waiting* (no event yet), *Auto* (running without events), *Roll*,
*Stopped*.

**Trigger point and delay.** *Trigger point* moves the event on the screen, from 0 % (left edge, only the time after it)
to 100 % (only the time before it). *Delay* (under *More* in the Horizontal section) shows a time long after or before
the event.

### Trigger settings

- **Level**: drag the *T* marker at the right edge, type a value, or press *Level 50 %*. The level is given in the unit
  of the channel and includes the probe factor.
- **Hysteresis** (*More*): noise up to this size does not cause false triggers, 0.3 divisions by default. A signal
  smaller than the hysteresis does not trigger.
- **Hold-off** (*More*): further events are ignored for this time. Set it a little longer than a burst, and every record
  starts at the beginning of the burst.
- **Coupling**: filters for the trigger only, the trace does not change.

| Coupling | Effect | Use it for |
|---|---|---|
| DC | No filter | Normal case |
| AC | Removes the DC part, the level counts from the mean of the trace as it is shown | A small signal on a large DC voltage |
| LF reject | Removes everything below about 50 kHz | Fast edges on hum |
| HF reject | Removes everything above about 50 kHz | Slow signals with noise |
| Noise reject | Double hysteresis | Noisy signals |

### Trigger types

The form shows only the fields that matter for the chosen type. The examples can be found under *Tools > Demo signals*.

| Type | Fires when | Typical use | Example |
|---|---|---|---|
| Edge | the signal crosses the level, rising, falling or either way | Nearly everything | RC low pass |
| Pulse width | a pulse ends that is shorter, longer, equal (±5 %), within or outside of a time | Glitches, wrong pulse lengths | Rare glitch |
| Runt | a pulse crosses the first level but not the second one | Bus conflicts, weak drivers | Runt pulses |
| Window | the signal enters or leaves the band between two levels | Supply voltage leaves its tolerance | - |
| Slope time | an edge takes longer or shorter than a time between two levels | Slow edges, overloaded outputs | Slow edge |
| Timeout | no edge follows for a certain time | Missing clock pulses, hanging bus | Missing pulse |
| Interval | the time between two like edges meets a condition | Wrong period, missing pulse | - |
| Nth edge | the Nth edge after a pause | The fifth bit of every transfer | - |
| Pattern | both channels have a state: high, low, rising, falling or any | Data while the clock rises, chip select active | - |
| Serial bus | a protocol decoder finds an element, with value and mask | A certain address, a wrong checksum | UART parity error |
| Video | a line or field of a PAL or NTSC signal begins | Composite video | PAL video, NTSC video |

Things to know:

- *Pulse width* fires at the **end** of the pulse, because its length is known only then. To see a line that hangs at one
  level, use *Timeout*: it fires as soon as the time is over.
- The two levels of *Runt*, *Window* and *Slope time* are dragged separately; the button *Levels 25/75 %* sets both.
- In a *Pattern* a time condition is possible when the pattern **ends**, for example "both high for longer than 1 ms".
- *Serial bus* takes protocol, wiring and options like the [decoder](#decoders) does. The value can be decimal,
  hexadecimal (`0x48`) or binary (`0b1010`); an empty field means any value. Only bits that are 1 in the mask are
  compared. The quickest way: decode the bus, select an event in the table and press *Trigger on this*.
- The trigger works on the unfiltered channel. For a noisy signal use *HF reject*, not the filter of the channel.
- The source can also be a math channel that is switched on.

## Vertical

Every channel has its section in the controls, with *More* for the seldom used settings.

| Setting | Meaning |
|---|---|
| Volts/div | 5 mV to 5 V per division in 1-2-5 steps at ×1, any value with Shift |
| Position | Moves the zero line. Dragging the marker at the left edge does the same |
| Coupling | DC: as it is. AC: without the DC part. GND: shows the zero line |
| Probe | ×0.1 to ×1000. Set it like the switch on the probe. All readings then refer to the tip of the probe |
| Label, Colour, Invert | A name beside the zero marker, also in the zoom window and in pictures; own colour; turned upside down |
| Probe factor, Unit, Scale, Offset | For other probes and for transducers, for example `10 A/V` for a clamp with 100 mV/A |
| Filter | Low pass (bandwidth limit), high pass, band pass, notch; order 1 to 12, four designs |
| Input range | Automatic, or fixed to ±5, ±2.5, ±1 or ±0.5 V |
| Deskew | Shifts the channel in time, to make up for cables of different length |
| Zero, Null | Adds a voltage to the reading. *Null* makes the present mean value zero. The automatic input range takes it into account |

**Ranges and resolution.** The scope has four input ranges. The smaller the range, the finer the steps of its 8-bit
converter:

| Range | Used at ×1 for | One step |
|---|---|---|
| ±5 V | 1 V/div and more | about 40 mV |
| ±2.5 V | 500 mV/div | about 20 mV |
| ±1 V | 200 mV/div | about 8 mV |
| ±0.5 V | 100 mV/div and less | 4 mV |

At 50 mV/div and below the picture is only magnified: at 5 mV/div one step of the converter is almost a whole division.
Use *High resolution* or *Average* there. The position of the trace also counts: a trace that is moved far from the
centre may need the next larger range. The status bar shows range, step and effective bits of the active channel.

**Clipping.** Voltages outside of the range are cut off by the converter. The program shows *CLIP + / -* in the badge of
the channel, draws the cut parts red and hatches the zone that the converter cannot see. Every measurement of a clipped
trace is wrong. Choose more volts per division or a probe with more attenuation.

**AC coupling.** An unmodified 6022BE has no coupling capacitor. *AC* removes the DC part by calculation, so the input
still has to take the whole voltage: 100 mV of ripple on 12 V needs a ×10 probe and stays coarse. The button says *AC sw*
as a reminder. If your scope has the AC/DC modification, tick *Preferences > Device > This scope has the AC/DC
modification*; the program then switches the relays.

**Filters** work on the trace and everything that is made from it: measurements, spectrum, decoders and export. With
*No delay* the filter runs forwards and backwards, so edges stay where they are.

## Horizontal

*Time/div* goes from 5 ns to 1000 s. The sample rate follows automatically: the fastest one that fits the screen into
one million samples and that the scope can stream without gaps.

| Time/div | One channel | Two channels |
|---|---|---|
| up to 2 ms | 24 MS/s | 12 MS/s |
| 5 ms | 16 MS/s | 12 MS/s |
| 10 ms | 10 MS/s | 10 MS/s |
| 20 ms | 5 MS/s | 5 MS/s |
| 50 ms | 2 MS/s | 2 MS/s |
| 100 ms | 1 MS/s | 1 MS/s |

Under *More* you can choose *Sample rate* and *Record* yourself, up to 16 million samples per channel. If a wish cannot
be fulfilled, the reason appears in the status bar and in the Acquisition section.

- **Very fast time bases.** At 24 MS/s the samples are 42 ns apart. Below 500 ns/div you see fewer than ten samples per
  division; the curve between them is calculated with sin(x)/x. The analog bandwidth of the scope is 20 MHz by the
  vendor's figure. No setting makes it faster.
- **30 MS/s (one channel) and 15 MS/s (two channels)** are only possible in blocks. Between two blocks the scope is
  blind. Choose the rate by hand, or *Acquisition > Streaming > Bursts*.
- **48 MS/s** is experimental: about 2000 samples at a time, CH1 only. Tick *Allow 48 MS/s* in the Acquisition section.
  Do not rely on times measured this way.
- **CH2 alone** needs both channels in the hardware, so the limits for two channels apply.

- **Long records.** If you choose a record that is longer than the screen, you can scroll through it while the scope runs,
  with Shift+wheel or in the overview strip. The view stays there from record to record.

**Roll mode.** From 200 ms/div on, new samples appear at the right and the trace moves to the left. This happens in the
trigger modes *Auto* and *Free*; *Normal* and *Single* wait for a real event also at slow time bases. The switch *Roll
mode* turns it on or off by hand.

**Zoom window (Z).** Shows a part of the record in a second window below. Move the blue frame, turn the wheel in the
zoom window, drag in it, or mark a rectangle with Shift+drag.

## Acquisition modes

| Mode | What it does | When to use it |
|---|---|---|
| Sample | Every sample as it was measured | Normal case |
| Peak detect | Smallest and largest value of every screen column at the full sample rate | Finding short spikes at slow time bases |
| High resolution | Mean of neighbouring samples | Slow or weak signals, also one-off events. Costs bandwidth |
| Average | Mean of several triggered records, 2 to 65536 | Repetitive signals in noise, at full bandwidth |
| Envelope | Smallest and largest value of all records | Amplitude and time jitter, drift |
| Equivalent time | Puts many records of a repetitive signal together, up to 50 points between two samples | Shape of fast edges. The signal must repeat exactly and the trigger must be stable |

**How many bits?** Averaging four values gives one extra bit, as long as there is at least one step of noise. *High
resolution* shows the bits gained: at 1 ms/div and one channel 24 samples become one point, which is 2.3 bits. *Extra
bits* asks for a certain number. This makes the picture finer; it does not make the scope more accurate.

**Segmented memory.** *Segments* takes this many triggered records one after the other with almost no pause, then
stops. All of them are in the [history](#history); the screen shows the last one. Use it for bursts with long pauses
between them.

**History** sets how many past records are kept, 200 by default.

## Display

| Setting | Choices |
|---|---|
| Trace | Smooth (sin x/x), straight lines, steps, dots only |
| Mark samples | Draws a dot at every sample when they are far enough apart. Shows what was measured and what was calculated |
| Persistence | Off, fading, infinite. Old traces stay on the screen: rare events become visible |
| Colours | Palette of the infinite persistence: how often a point was hit |
| Grid | Full, half, cross hair, none; with intensity |
| Theme | Dark, light, high contrast, print (white) |
| Smooth edges | Switch it off on slow computers and remote desktops |

Persistence also collects the records between two pictures, as far as the computer keeps up. *Acquire > Clear history
and averages* wipes it.

![Infinite persistence of random data above, the eye diagram below](images/manual/eye.png)

## Cursors

Press **C** or choose the kind in the Cursors section:

- **Time**: two vertical lines. The box shows both times, the difference, its reciprocal as a frequency, and the level of
  every trace.
- **Level**: two horizontal lines in the unit of the chosen trace.
- **Time and level**: both, independent of each other. The box also shows the slope.
- **Track the trace**: two vertical lines whose level follows the trace.

Drag the lines with the mouse. With **Ctrl** they snap to edges, and level cursors to base, middle, top or zero. With
**Shift** both move together. *Bring into view*, or a double click on a cursor, puts them at a quarter and three quarters of
what the screen shows now. The box can be dragged into another corner.

![Two sines with cursors](images/manual/cursors.png)

## Measurements

Open the panel with **F5**. *Add* shows all measurements with a search field and their present values; *Quick set* adds
a group for voltage, time, two channels or audio. *All values* measures everything at once.

![Measurements with statistics and a histogram](images/manual/measurements.png)

- **Value** belongs to the newest record. **Mean, minimum, maximum, σ and count** cover all records since *Reset*.
- **Gate** chooses the part of the record that is measured; see below.
- **Levels** sets the reference levels for rise time, width and delay, normally 10, 50 and 90 % between base and top.
- **Trend and histogram** show the selected measurement over time or as a distribution. *Each cycle* takes every period
  of the newest record instead of one value per record; that shows the modulation of a PWM signal.
- A dash means *not measurable*. The column *Note* says why, for example *clipped* or too few periods on the screen.
- The strip below the screen shows the values too. Switch it off under *Display > Measurements*.

**Gates**

| Gate | Measured part |
|---|---|
| Screen | What the screen shows, also after a stopped record was moved, and in roll mode |
| Zoom window | What the zoom window shows. Without a zoom window: the screen |
| Between cursors | The part between the two time cursors |
| Whole record | Everything that the overview strip shows |

- If the screen holds fewer than ten samples, for example below 100 ns/div with two channels, or no part of the record,
  the whole record is measured. The *Note* says so.
- Moving the cursors or the zoom window measures again at once and starts the statistics again. Outside of the
  record there is no value; with fewer than ten samples the note says that the values are rough.

Top and base are the most frequent values of the upper and lower half of the signal, not the extremes. A square wave
with ringing therefore has a sensible amplitude and overshoot, as long as enough of the flat parts are on the screen.

**Sign of delay and phase.** The delay is positive if source 2 comes later. The phase is negative if source 2 lags, as in
a Bode plot. Many scopes use the opposite sign for the phase.

The *Key* is the name for the [command line](#command-line), scripts and SCPI.

<!-- table: measurements, generated by docs/make_tables.py -->

### Voltage

| Name | Key | Unit | Meaning |
|---|---|---|---|
| Peak-peak | `vpp` | V | Maximum minus minimum. |
| Maximum | `vmax` | V | Highest value. |
| Minimum | `vmin` | V | Lowest value. |
| Peak | `vpeak` | V | Largest distance from zero. |
| Top | `vtop` | V | Most frequent value of the upper half (high state); the maximum if there is none. |
| Base | `vbase` | V | Most frequent value of the lower half (low state); the minimum if there is none. |
| Middle | `vmid` | V | Half way between base and top. |
| Amplitude | `vamp` | V | Top minus base. |
| Mean | `vavg` | V | Mean of the whole record. |
| Rectified mean | `vrect` | V | Mean of the absolute value. |
| RMS | `vrms` | V | Root mean square of the whole record, DC included. |
| AC RMS | `vrms_ac` | V | Root mean square after removing the mean (standard deviation). |
| Cycle mean | `cycle_mean` | V | Mean over whole cycles. |
| Cycle RMS | `cycle_rms` | V | RMS over whole cycles, DC included. |
| Cycle AC RMS | `cycle_rms_ac` | V | RMS over whole cycles without the mean. |
| Overshoot + | `overshoot_pos` | % | (Maximum - top) / amplitude. |
| Overshoot - | `overshoot_neg` | % | (Base - minimum) / amplitude. |
| Preshoot + | `preshoot_pos` | % | Dip below base just before rising edges / amplitude. |
| Preshoot - | `preshoot_neg` | % | Peak above top just before falling edges / amplitude. |
| Crest factor | `crest_factor` | - | Peak / RMS. |
| Form factor | `form_factor` | - | RMS / rectified mean. |
| Ripple | `ripple` | % | AC RMS / DC mean; needs a DC part of at least 1 % of peak-peak. |
| Ripple p-p | `ripple_pp` | % | Peak-peak / DC mean; needs a DC part of at least 1 % of peak-peak. |
| Level dBV | `dbv` | dBV | RMS relative to 1 V. |
| Level dBu | `dbu` | dBu | RMS relative to 0.7746 V. |
| Level dBm | `dbm` | dBm | Power in 50 ohm relative to 1 mW. |
| Power in 50 ohm | `power` | W | RMS squared / 50 ohm. |

### Time

| Name | Key | Unit | Meaning |
|---|---|---|---|
| Period | `period` | s | Mean period of all whole cycles; gaps between bursts are left out. |
| Frequency | `freq` | Hz | Reciprocal of the mean period. |
| Rise time | `rise_time` | s | Mean time of rising edges between the lower and upper threshold (10 % and 90 %). |
| Fall time | `fall_time` | s | Mean time of falling edges between the upper and lower threshold (90 % and 10 %). |
| Rise time 20-80 % | `rise_time_20_80` | s | Mean time of rising edges from 20 % to 80 %. |
| Fall time 80-20 % | `fall_time_20_80` | s | Mean time of falling edges from 80 % to 20 %. |
| Width + | `width_pos` | s | Mean width of complete positive pulses. |
| Width - | `width_neg` | s | Mean width of complete negative pulses. |
| Duty + | `duty_pos` | % | High time / period over whole cycles. |
| Duty - | `duty_neg` | % | Low time / period over whole cycles. |
| Burst width | `burst_width` | s | First to last edge of a burst; bursts are separated by gaps of at least 2.5 periods. |
| Slew rate + | `slew_rise` | V/s | Mean slope of rising edges between the thresholds. |
| Slew rate - | `slew_fall` | V/s | Mean slope of falling edges between the thresholds (negative). |
| Time of maximum | `time_max` | s | Time of the first maximum relative to the trigger. |
| Time of minimum | `time_min` | s | Time of the first minimum relative to the trigger. |
| Time of first edge | `time_edge` | s | Time of the first 50 % crossing relative to the trigger. |
| Shortest period | `period_min` | s | Shortest single period. |
| Longest period | `period_max` | s | Longest single period. |
| Pulse rate | `pulse_rate` | Hz | Rising edges per second of record; also for irregular pulses. |
| Settling time + | `settling_time` | s | From a rising edge until the signal stays within 5 % of the amplitude around top. |
| Settling time - | `settling_time_fall` | s | From a falling edge until the signal stays within 5 % of the amplitude around base. |

### Area

| Name | Key | Unit | Meaning |
|---|---|---|---|
| Area | `area` | Vs | Integral over the record; parts below zero count negative. |
| AC area | `area_ac` | Vs | Area between the waveform and its mean, always positive. |
| Area above zero | `area_pos` | Vs | Integral of the parts above zero. |
| Area below zero | `area_neg` | Vs | Integral of the parts below zero (negative). |
| Cycle area | `cycle_area` | Vs | Mean integral over one cycle. |

### Count

| Name | Key | Unit | Meaning |
|---|---|---|---|
| Rising edges | `edges_rising` | - | Number of rising edges. |
| Falling edges | `edges_falling` | - | Number of falling edges. |
| Edges | `edges_total` | - | Number of edges of both directions. |
| Pulses + | `pulses_pos` | - | Number of complete positive pulses. |
| Pulses - | `pulses_neg` | - | Number of complete negative pulses. |
| Whole cycles | `cycles` | - | Number of whole cycles used by the cycle measurements. |

### Two-channel

| Name | Key | Unit | Meaning |
|---|---|---|---|
| Delay rise to rise | `delay_rr` | s | Mean delay from rising edges of source 1 to the nearest rising edges of source 2; positive if source 2 is later. |
| Delay fall to fall | `delay_ff` | s | Mean delay from falling edges of source 1 to the nearest falling edges of source 2; positive if source 2 is later. |
| Delay rise to fall | `delay_rf` | s | Mean delay from rising edges of source 1 to the nearest falling edges of source 2; positive if source 2 is later. |
| Delay fall to rise | `delay_fr` | s | Mean delay from falling edges of source 1 to the nearest rising edges of source 2; positive if source 2 is later. |
| Delay (correlation) | `delay_corr` | s | Shift that makes the two waveforms most alike; positive if source 2 is later. |
| Phase (edges) | `phase_rr` | ° | Phase of source 2 against source 1 from rising edges; negative if source 2 lags. |
| Phase (fundamental) | `phase_fft` | ° | Phase of source 2 against source 1 at the fundamental of source 1; negative if source 2 lags. |
| Gain | `ratio` | dB | AC RMS of source 2 / AC RMS of source 1 in dB. |
| Gain factor | `ratio_linear` | - | AC RMS of source 2 / AC RMS of source 1. |
| Coherence | `coherence` | - | 0 ... 1: how much of source 2 follows source 1 at the fundamental. |
| Setup time (rising clock) | `setup_time` | s | Shortest time from an edge of the data (source 1) to the next rising clock edge (source 2). |
| Hold time (rising clock) | `hold_time` | s | Shortest time from a rising clock edge (source 2) to the next edge of the data (source 1). |
| Setup time (falling clock) | `setup_time_fall` | s | Shortest time from an edge of the data (source 1) to the next falling clock edge (source 2). |
| Hold time (falling clock) | `hold_time_fall` | s | Shortest time from a falling clock edge (source 2) to the next edge of the data (source 1). |

### Quality

| Name | Key | Unit | Meaning |
|---|---|---|---|
| Period jitter | `period_jitter` | s | Standard deviation of the single periods. |
| Cycle-cycle jitter | `cycle_jitter` | s | RMS change from one period to the next. |
| Width jitter | `width_jitter` | s | Standard deviation of the positive pulse widths. |
| Bit rate | `bit_rate` | bit/s | Reciprocal of the unit interval of a data signal; a clock shows twice its frequency. |
| THD | `thd` | % | RMS of harmonics 2 to 10 / RMS of the fundamental. |
| THD+N | `thdn` | % | RMS of everything except the fundamental / RMS of the fundamental. |

<!-- end of table -->

### Counter, voltmeter and totaliser

*Measure > Counter, voltmeter and totaliser* shows large digits.

- **Voltmeter**: DC, AC, AC+DC and peak-peak of one channel, with lowest and highest reading, *Null*, and a bar that shows
  how much of the input range is used. Coupling and filters of the channel have no influence. A change of probe, unit,
  scale, offset or *Invert* starts the lowest and highest reading again and releases *Null*. 8 bits are no multimeter: the
  panel shows how large one step of the converter is.
- **Counter**: measures whole periods over a gate time of 0.1, 1 or 10 s, without gaps between the records. The panel
  shows how many digits are meaningful. Resolution is not accuracy: the crystal of the scope decides. If you have a
  reference frequency, *Options > Calibrate* works out the error of the crystal in ppm and stores it for this scope.
- **Total**: counts edges since the last reset. *rpm* converts the frequency with the pulses per revolution. The total
  stands still while the panel is closed or behind another tab, unless you tick *Options > Count while this panel is
  hidden*. A minimised window does not stop it.

## Math

*Analyse > Math and reference traces* has four calculated traces. Type an expression and press Enter; that switches the
channel on. Math traces can be moved, measured, decoded, transformed and triggered on like channels.

- Operands are `CH1`, `CH2`, `MATH1` to `MATH4`, `REF1` to `REF4`, numbers with prefixes (`10k`, `3u`), and the constants
  `t` (time, 0 at the trigger), `dt`, `fs`, `pi` and `e`.
- Operators are `+ - * / // %`, power `**`, comparisons (`<`, `>=`, `==`), `and`, `or`, `not`.
- *Unit* is worked out from the expression if the field is empty: volts times amperes gives watts.
- A wrong expression is marked where the mistake is, and the old one stays in use.

*Preset* has the usual calculations:

<!-- table: math_presets, generated by docs/make_tables.py -->

| Preset | Expression |
|---|---|
| CH1 + CH2 | `CH1 + CH2` |
| CH1 - CH2 (differential) | `CH1 - CH2` |
| CH2 - CH1 | `CH2 - CH1` |
| CH1 × CH2 | `CH1 * CH2` |
| CH1 / CH2 | `CH1 / CH2` |
| Power (CH1 = V, CH2 = A) | `CH1 * CH2` |
| Energy (CH1 = V, CH2 = A) | `integ(CH1 * CH2)` |
| Common mode | `(CH1 + CH2) / 2` |
| Magnitude of X and Y | `sqrt(sq(CH1) + sq(CH2))` |
| Correlation over lag | `xcorr(CH1, CH2)` |
| Inverted | `-CH1` |
| Without DC | `ac(CH1)` |
| Absolute value (rectifier) | `abs(CH1)` |
| Square | `sq(CH1)` |
| Derivative | `diff(CH1)` |
| Integral | `integ(CH1)` |
| Integral without offset | `integ(CH1, 1)` |
| Moving average, 15 samples | `avg(CH1, 15)` |
| Low pass, 10 kHz | `lowpass(CH1, 10k)` |
| High pass, 100 Hz | `highpass(CH1, 100)` |
| Band pass, 300 Hz to 3.4 kHz | `bandpass(CH1, 300, 3.4k)` |
| Remove 50 Hz hum | `notch(CH1, 50)` |
| Remove 60 Hz hum | `notch(CH1, 60)` |
| Remove spikes | `medfilt(CH1, 5)` |
| RMS envelope | `sqrt(avg(sq(ac(CH1)), 200))` |
| AM envelope | `envelope(CH1)` |
| FM: frequency over time | `freq(CH1)` |
| Frequency per cycle | `cycle_freq(CH1)` |
| PWM: duty cycle | `cycle_duty(CH1) * 100` |
| Logic AND at 1.4 V | `CH1 > 1.4 and CH2 > 1.4` |
| Comparator with hysteresis | `schmitt(CH1, 0.8, 2.0)` |

<!-- end of table -->

*Functions* opens the list with explanations. Filters work without phase shift.

<!-- table: functions, generated by docs/make_tables.py -->

**Arithmetic**

| Function | Result |
|---|---|
| `abs(x)` | Absolute value. |
| `sign(x)` | -1, 0 or 1. |
| `floor(x)` | Next integer below. |
| `ceil(x)` | Next integer above. |
| `sqrt(x)` | Square root; no result for x < 0. |
| `sq(x)` | Square. |
| `round(x, digits=0)` | Round to a number of decimals. |
| `clip(x, low, high)` | Limit x to the range low ... high. |
| `min(a, ...)` | Smallest of several arguments, sample by sample; min(CH1) is the minimum of the record. |
| `max(a, ...)` | Largest of several arguments, sample by sample; max(CH1) is the maximum of the record. |

**Exponential and trigonometric**

| Function | Result |
|---|---|
| `exp(x)` | e to the power of x. |
| `ln(x)` | Natural logarithm; no result for x <= 0. |
| `log10(x)` | Logarithm to base 10. |
| `log2(x)` | Logarithm to base 2. |
| `sin(x)` | Sine of x in radians. |
| `cos(x)` | Cosine of x in radians. |
| `tan(x)` | Tangent of x in radians. |
| `asin(x)` | Arc sine in radians. |
| `acos(x)` | Arc cosine in radians. |
| `atan(x)` | Arc tangent in radians. |
| `sinh(x)` | Hyperbolic sine. |
| `cosh(x)` | Hyperbolic cosine. |
| `tanh(x)` | Hyperbolic tangent. |
| `atan2(y, x)` | Angle of the point (x, y) in radians, -pi ... pi. |
| `db(x)` | 20 log10 \|x\|. |
| `dbv(x)` | 20 log10 \|x / 1 V\|. |

**Logic**

| Function | Result |
|---|---|
| `where(condition, a, b)` | a where the condition is true (not 0), else b. |
| `deadband(x, width)` | x where \|x\| > width, else 0. |
| `schmitt(x, low, high)` | Comparator with hysteresis: 1 from x >= high until x <= low. |

**Whole record**

| Function | Result |
|---|---|
| `mean(x)` | Mean value of the record. |
| `rms(x)` | Root mean square of the record, DC included. |
| `std(x)` | Standard deviation of the record = AC RMS. |
| `median(x)` | Median of the record. |
| `vpp(x)` | Peak-to-peak value of the record. |
| `normalise(x)` | Scales the record to 0 ... 1. |
| `xcorr(x, y)` | Correlation -1 ... 1 of the AC parts; the time axis is the lag, a peak at t > 0 means that y comes later than x. |

**Calculus**

| Function | Result |
|---|---|
| `diff(x, n=5)` | Derivative dx/dt: slope of a straight line fitted to n samples. A larger n gives less noise. |
| `integ(x, remove_mean=0)` | Integral over time, starting with 0 at the left end. integ(x, 1) removes the mean first, so that an offset does not run away. |
| `cumsum(x)` | Running sum of the samples. |

**Filters**

| Function | Result |
|---|---|
| `lowpass(x, fc, order=2)` | Butterworth low pass without phase shift; -6 dB at fc because it runs forwards and backwards. |
| `highpass(x, fc, order=2)` | Butterworth high pass without phase shift; -6 dB at fc. |
| `bandpass(x, f1, f2, order=2)` | Keeps f1 ... f2, without phase shift. |
| `bandstop(x, f1, f2, order=2)` | Removes f1 ... f2, without phase shift. |
| `notch(x, f0, q=10)` | Removes one frequency, e.g. 50 Hz hum; width = f0 / q. |
| `avg(x, n)` | Moving average over n samples, centred (n is made odd) |
| `medfilt(x, n)` | Moving median over n samples (at most 501): removes spikes, keeps edges. |
| `detrend(x)` | Subtracts the best straight line. |
| `ac(x)` | Subtracts the mean of the record. |

**Time**

| Function | Result |
|---|---|
| `delay(x, seconds)` | Shifts x to later times (negative: earlier); no result where x is unknown. |
| `resample(x, rate, mode=1)` | x as if sampled only rate times per second, without a filter before it, so aliasing shows. Between those samples: mode 0 holds the value, 1 draws straight lines, 2 follows sin(x)/x. |

**Modulation**

| Function | Result |
|---|---|
| `envelope(x)` | Amplitude of the AC part (Hilbert transform): demodulates AM. |
| `hilbert_phase(x)` | Phase of the AC part in degrees, continuous over many periods. |
| `freq(x, n=21)` | Instantaneous frequency of a sine-like signal, smoothed over n samples: demodulates FM. |

**Trend per cycle**

| Function | Result |
|---|---|
| `cycle_freq(x)` | Frequency of each cycle, drawn as steps. |
| `cycle_period(x)` | Period of each cycle, drawn as steps. |
| `cycle_width(x)` | Width of the positive pulse of each cycle, drawn as steps. |
| `cycle_duty(x)` | Duty cycle of each cycle, 0 ... 1: demodulates PWM, drawn as steps. |
| `cycle_mean(x)` | Mean value of each cycle, drawn as steps. |
| `cycle_rms(x)` | RMS value of each cycle, drawn as steps. |

<!-- end of table -->

### Reference traces

The page *References* of the same panel keeps up to four copies of traces: *Store* takes a trace, *Load* and *Save* use
files. Scale, position and time offset can be changed. Use a reference to compare a repaired board with a good one.
Right-click on the screen and choose *Store … as reference* for the quickest way.

## Spectrum

**F2** opens the spectrum (FFT) of the record. Everything on the *Peaks* page refers to the shown span. The spectrum is
computed only while the panel is open and its tab is in front, or while an average or peak hold is running.

![Two tones of 19 and 20 kHz and their intermodulation products](images/manual/spectrum.png)

- **Zoom** with the wheel at the pointer, drag to move, double-click for the full span. Over the level axis, the wheel
  moves the reference level and Ctrl+wheel changes the scale.
- **Average**: *RMS average* smooths the noise, *Exponential* follows slow changes, *Peak hold* keeps the highest value. A
  change of channel, math, time base or acquisition settings starts them again. Unit and load can be changed at any time.
- **Hold** freezes this display while the scope runs on.
- **Harmonics** marks the multiples of the strongest line. The page *Quality* shows THD, THD+N, SNR, SINAD, SFDR and the
  effective number of bits.
- **Click** on a line to put a marker on it. The readout then shows the distance to the marker.

**Resolution.** The line below the plot shows the resolution bandwidth (RBW). It is the reciprocal of the record length,
times a factor of the window. To separate lines that are close together, use a slower time base, not more samples.

**Units.** dBV, dBu, dBm (with the load resistance), dBc (relative to the strongest line), volts RMS or peak, and noise
density in dBV/√Hz or V/√Hz.

**What limits it.** The noise and distortion figures include those of the scope. An ideal 8-bit converter has a
signal-to-noise ratio of about 50 dB. Compare with a clean source before you trust small THD values. Averaging lowers
the visible noise floor, not the distortion.

**Aliasing.** A signal above half the sample rate appears at a wrong, lower frequency. The scope has no filter against
that at low sample rates. To check a line, change the sample rate: a real one stays where it is. The program warns of
strong lines near half the sample rate.

**Windows**

<!-- table: windows, generated by docs/make_tables.py -->

| Window | Good for |
|---|---|
| Rectangular | Whole number of periods in the record, or transients. |
| Bartlett (triangle) | Simple, little used today. |
| Hann | Good first choice for unknown signals. |
| Hamming | Closely spaced tones of similar level. |
| Blackman | Weak tones away from a strong one. |
| Blackman-Harris | Distortion and spurs, 92 dB side lobes. |
| Nuttall | Distortion and spurs, 93 dB side lobes. |
| Flat top | Best amplitude accuracy, poor resolution. |
| Kaiser (β = 10) | Near-optimal compromise. |
| Gaussian (σ = N/8) | Smooth lobe without side-lobe structure. |
| Tukey (α = 0.25) | Transients that must keep their energy. |
| Cosine | Narrow lobe with modest side lobes. |
| Bohman | Fast side-lobe roll-off. |
| Parzen | Fast side-lobe roll-off, never negative. |

<!-- end of table -->

### Spectrogram

*Analyse > Spectrogram* shows how the spectrum changes. *Over time* adds one line per record, the newest at the top. *In
the record* divides one record into short pieces: time to the right, frequency up. Long FFT sizes separate close
frequencies, short ones show quick changes. Try the demo signal *Frequency sweep*. No lines are added while another tab
covers the panel.

## Decoders

**F6** opens the protocol decoder. *Add* chooses a protocol; several decoders can run at the same time, also on the same
channels.

![An I²C transfer on the screen and in the event table](images/manual/decoder.png)

1. **Wiring**: assign the lines of the protocol to channels. The scope has two, so a bus with more lines can only be
   decoded in part: SPI for example needs the clock and *one* of the other lines.
2. **Threshold**: *Auto* finds the logic level from the signal and shows it. Enter it by hand if the line is quiet most
   of the time.
3. **Options**: baud and bit rates are measured if they are left on automatic. *Use measured rate* fixes the value, which
   helps with short or noisy records.

Decoded elements appear below the traces, with more text the more you zoom in. Single bits, bytes and whole frames have
separate lines. Errors are red.

The **table** lists all events of the record. Search for text or values, show only errors, switch between hexadecimal,
decimal and ASCII. A click moves the view to the event. *Trigger on this* sets a serial trigger to the selected event.
*Export* writes the table as CSV.

Rules of thumb: use at least ten samples per bit, and a time base at which at least one whole frame is on the screen.
Without errors but with nonsense, check bit order, polarity and the ground of the probe.

<!-- table: decoders, generated by docs/make_tables.py -->

| Protocol | Key | Lines | Options |
|---|---|---|---|
| 1-Wire | `onewire` | DQ | Speed |
| CAN / CAN FD | `can` | CAN (RX, CAN_H, CAN_L or H - L) | Bit rate, Signal, FD data bit rate, Sample point, FD data sample point |
| DALI (IEC 62386) | `dali` | DALI bus | Idle level, Half bit time, Check repetition |
| DCC (NMRA) | `dcc` | Track signal | Speed steps, Shortest preamble, Programming track, Check bit timing |
| DMX512 / RDM | `dmx512` | DMX (Data+) | Inverted, Show slots as |
| Infrared NEC | `ir_nec` | Infrared signal | Polarity, Leader, Unit time, Check inverted command |
| Infrared RC-5 | `ir_rc5` | Infrared signal | Polarity, Half bit time |
| I²C / SMBus | `i2c` | SCL, SDA | Address format, Mark clock pauses |
| I²S audio | `i2s` | Bit clock (SCK), Data (SD), Word select (WS) (optional) | Format, Bits per sample, Clocks per slot, First bit, Data valid at, Swap left and right, Show samples as |
| LIN | `lin` | LIN | Baud rate, Checksum, Data bytes |
| Manchester / biphase | `manchester` | Data | Line code, Bit rate, Timing tolerance, Bits per word, Bit order, Sync pattern, Skip bits, Words per frame |
| MIDI | `midi` | MIDI | Inverted, Middle C (note 60) is |
| Modbus RTU | `modbus` | Bus (RS-485) or TX, RX (RS-232 only) (optional) | Baud rate, Parity, Stop bits, Inverted, Frame gap |
| PS/2 | `ps2` | Clock, Data | Device |
| PWM | `pwm` | PWM signal | Mode, Active level, Cycles per value, Servo: shortest pulse, Servo: longest pulse, Servo: angle at shortest, Servo: angle at longest |
| Quadrature encoder | `quadrature` | A, B | Counting, Lines per revolution, Reverse direction, Standstill after |
| SENT (SAE J2716) | `sent` | SENT | Tick time, Data nibbles, CRC, Serial message, Signal 2 low nibble first, Inverted input |
| SPI | `spi` | SCK, MOSI (optional), MISO (optional), CS (optional) | Mode, Bit order, Word size, CS active, Frame timeout |
| Two-line state | `parallel2` | Bit 0, Bit 1 | Minimum duration, State names, Active low lines |
| UART / RS-232 / RS-485 | `uart` | TX (optional), RX (optional) | Baud rate, Data bits, Parity, Stop bits, Bit order, Inverted (RS-232 levels), Packet gap |
| WS2812 / SK6812 LEDs | `ws2812` | Data | Colour order, Reset time, Pulse threshold, Inverted input |

<!-- end of table -->

## Analysis tools

### XY plot

**F7** draws one trace against the other. *Line* shows the newest record, *Density* the time that the figure stays at a
point, with persistence. The table shows phase, ratio and correlation when both signals are sines of one frequency.

*I-V curve* makes a component tester: connect the part in series with a resistor to a sine from a generator or a small
isolated transformer, choose the *Circuit*, and enter the value of the resistor. X becomes the voltage across the part, Y
the current through it.

| Circuit | Connect X (CH1) to | Connect Y (CH2) to |
|---|---|---|
| Resistor to ground | the source, which is the top of the part | the point between part and resistor |
| Resistor to the source | the source, before the resistor | the point between resistor and part |
| Y is the drop | the part | the resistor, for example with a differential probe |

Both ground clips belong to the common ground, because they are connected inside the scope. Curve, circuit and resistor are
stored in sessions and presets.

### Mask test

**F4** compares every triggered waveform with limits, not only those that are drawn. Records without a trigger, which the
trigger mode *Auto* takes between two events, and roll mode are not tested. Only in the mode *Free* is every record tested.

1. Show a good waveform and press *Create from trace*. The tolerances are given in divisions. *Standard shapes* builds a
   mask for a sine, a square wave or a single pulse instead.
2. *Edit limits* moves single points, in the plot or by typing.
3. Choose what happens when a waveform fails: stop, beep, save the waveform (100 files per run at most). Stopping takes a
   moment, so some more waveforms may be tested and counted.

The panel counts tested, passed and failed waveforms and shows the smallest distance to the limits. Masks can be saved
as files. The present mask is also part of sessions and comes back at the next start of the program.

![A runt pulse fails the mask test](images/manual/mask.png)

### Power analysis

*Analyse > Power analysis* needs a voltage on one channel and a current on the other. Read [Safety](#safety) first: for
mains you need an isolated differential probe and a current clamp.

Set the attenuation of the voltage probe and the output of the current probe in the panel. Then there are four pages:

- **Power**: active, apparent, reactive and non-active power, power factor, cos φ, crest factor, distortion, energy, and
  the power over time.
- **Harmonics**: the current up to order 40 beside the limits of IEC 61000-3-2 for the classes A to D. This is an
  indication, not a certified test.
- **Ripple**: ripple of a supply voltage, with switching spikes separated from it.
- **Switching loss**: energy of every turn-on and turn-off, and the conduction loss. Enter the on-resistance: eight bits
  cannot resolve the small on-state voltage beside the blocking voltage.

*Hold as input power* remembers the present power. Measure the output afterwards to see the efficiency.

At high frequencies the delay between voltage and current probe falsifies the result. Correct it with *Deskew*.

![Harmonics of a rectifier current and their limits](images/manual/power.png)

### Jitter and eye diagram

*Analyse > Jitter and eye diagram* measures how exact edges are:

- **Time interval error (TIE)**: distance of every edge from an ideal clock. Also for data signals.
- **Period, cycle-to-cycle and half-period jitter**: for clocks.
- **Eye diagram**: all bits of a data signal on top of each other, with height, width, level, rise time and an optional
  mask.

The clock is recovered from the edges, or given as *Bit or clock rate*. *Track drift* lets it follow slow changes like a
receiver does. *Check mask* draws a hexagon in the middle of the eye and counts the samples inside it; *Width* and *Height*
set its size. All of this is stored in sessions and presets.

The edges are interpolated between samples, and the clock of the scope has jitter of its own. Nobody has measured it for
this program. Compare with a crystal oscillator before you trust values below a few nanoseconds.

### Frequency response (Bode)

*Tools > Frequency response (Bode)* applies a sine of changing frequency to a circuit and draws gain and phase. The source is
the sound output of the PC (up to about 20 kHz), or your own generator that you set step by step.

1. Connect the source to the input of the circuit and to CH1, the output of the circuit to CH2. The page *Wiring* shows
   a drawing. A sound output delivers no DC and only a small voltage. Never connect it to a circuit with its own voltage.
2. Choose start, stop and number of points, and press *Run sweep*. The program sets range and time base for every point
   and restores your settings afterwards. If the scope is unplugged meanwhile, the sweep ends with a message, and the points
   that were measured stay.
3. Read the -3 dB points, phase and gain margin below the plot, or drag the markers A and B.

To remove the error of probes and channels, replace the circuit by a wire, run a sweep, press *Use as reference* and tick
*Normalise*. With the demo device a simulated RC low pass is measured.

![Gain and phase of an RC low pass](images/manual/bode.png)

### History

**F8** opens the records of the last minutes: 200 by default, limited by 256 MB of memory. Records in roll mode are not
kept.

- Step through them, play them, or choose one in the table. The scope stops and shows the old record; measurements,
  decoders and spectrum work on it. Looking at old records does not change the statistics.
- The newest entry is the stopped record with everything that is in the memory. The older ones follow the settings of the
  channels, such as probe, unit, offset and *Invert*. A filter, AC coupling or GND that was on when they were taken cannot be
  removed any more; the screen says so.
- **Overlay** draws all records on top of each other.
- **Search** finds records by a measured value (for example *peak-peak above 4 V*) or by the present trigger condition.
- **Segments** takes a number of triggered records with almost no pause between them.
- **Save** writes the selected records into a session file.

## Recording and logging

The recorder (**F3**) has two pages.

**Samples** writes the raw stream to disk without gaps, for as long as there is space. Sample rate and channels are those
of the time base; the panel shows how much space an hour needs. 12 MS/s with two channels are 24 MB per second, or 86 GB
per hour. Choose a slower rate if you do not need this one: set *Sample rate* by hand in the Horizontal section.

- The scope has to keep running. The start therefore changes the trigger mode *Single* into *Normal* and switches segments
  off; the status bar says so, and Ctrl+Z takes it back.
- A yellow lamp and *Paused* mean that no samples arrive, because the scope was stopped or unplugged. *Run* continues the same
  file, with a gap. *Stop recording* finishes it.
- You can limit time and file size. Recording ends in any case when less than 0.5 GB are free.
- *Gaps* counts interruptions: lost samples, a changed time base, or a disk that is too slow.
- The file holds the plain codes of the converter. If you correct the probe factor, unit, offset or inversion while a
  recording is going on, the correction applies to **all** of it, and the line above the recording says so. After a wrong
  probe factor that you notice too late, open the recording, set CH1 and CH2 right and press *Use channel settings*; *Export
  range* saves a recording with them. If you move the switch on the probe instead, start a new recording.
- When you change to another scope or to demo signals, the recording ends. So does the measurement log.
- If the program or the PC stops in the middle, the file stays readable up to the last seconds.
- *Open* shows a recording of any size. Drag the marked window, zoom with the wheel. *Show in scope* loads the visible
  range for measurements, decoding and spectrum; *Export range* saves it in another format.

**Measurement log** writes measured values into a CSV file at an interval between 0.1 s and one day.

- It takes the measurements from the Measurements panel. Tick those you want.
- *Value* decides what is written of all values since the last row: the last, the mean, the smallest or the largest.
- *Alarm* watches a limit, with hysteresis and delay, and can beep. Alarms get their own column.
- *One file per day* starts a new file at midnight.
- As for a recording, the start replaces the trigger mode *Single* and switches segments off.
- A yellow lamp and *The new rows are empty* mean that there is nothing to measure: the scope is stopped, unplugged, or
  waits for a trigger. The log goes on, with empty fields.

The program keeps the PC awake while the scope runs. A log goes on while its panel is closed, but not when the program
is closed.

## Files and formats

| Ending | Content |
|---|---|
| `.s6022` | Session: settings, waveforms, history, references, decoded data. It is a ZIP archive with NumPy and JSON files |
| `.s6rec` | Recording of the raw stream |
| `.s6preset` | Exported presets |

**Sessions.** Ctrl+S saves everything on the screen and in the memory, with the mask of the mask test and the place to which a
stopped record was moved. Ctrl+O opens it again. *File > Open recent* lists the last files. You can also drop a file on
the window. A file is shown with the settings that it contains; [Whose settings are in use](#whose-settings-are-in-use)
says how to get back to your own, or to keep those of the file.

The settings of the program are saved by themselves and come back at the next start. If they cannot be saved when you
close the program, a message says why.

**Screenshots.** F12 saves the screen as PNG and copies it to the clipboard. *File > Open file folder* shows where.

**Import.** *File > Import waveform* and *Open* read, besides the program's own files: CSV and other text tables with any
separator and decimal sign, from OpenHantek, LTspice, Rigol, Siglent and Tektronix among others, WAV, sigrok sessions,
NumPy and MATLAB files. If a file has no time information, the program asks for the sample rate. The first two signals
become CH1 and CH2, further ones references. Files of the original program from Hantek are supported by their
description only; no example was available to test this.

**Folders** (they are shown and opened under *Preferences > Files*):

| What | Installed version | Portable version |
|---|---|---|
| Exports, screenshots, recordings | `Documents\Scope Studio 6022` | `data\export` |
| Settings and presets | `%APPDATA%\ScopeStudio6022` | `data\config` |
| Calibration | `%APPDATA%\ScopeStudio6022\calibration` | `data\calibration` |
| Log files | `%LOCALAPPDATA%\ScopeStudio6022\logs` | `data\logs` |

### Exporting data

**Ctrl+E** opens the export window. It has five parts: waveform, measurements, decoded data, spectrum and picture.

- Choose the traces and the time range: whole record, screen, zoom window, between the cursors, or typed times. While the
  scope runs, only the part on the screen is available. Stop first to export the whole memory.
- Decoded data are those of the chosen time range.
- For CSV choose separator and decimal sign as your spreadsheet expects them: many European versions of Excel want
  semicolon and comma. *Tab-separated text for Excel* opens with a double click.
- The preview shows the first lines and the size.
- *Copy* puts the same data on the clipboard.

<!-- table: formats, generated by docs/make_tables.py -->

| Format | Ending | Length |
|---|---|---|
| CSV text | `.csv` | any |
| Tab-separated text for Excel | `.tsv` | any |
| Excel workbook | `.xlsx` | up to 16 M samples per trace |
| JSON | `.json` | any |
| NumPy archive | `.npz` | up to 16 M samples per trace |
| MATLAB file | `.mat` | up to 16 M samples per trace |
| WAV audio | `.wav` | any |
| Value change dump (logic) | `.vcd` | up to 16 M samples per trace |
| sigrok session | `.sr` | up to 16 M samples per trace |
| Scope Studio session | `.s6022` | up to 16 M samples per trace |

<!-- end of table -->

The last column applies to a range of a recording that is larger than the memory. WAV holds 16-bit numbers or floating
point numbers; VCD and sigrok sessions can hold logic levels. *Picture* writes PNG up to 4K or SVG, in the colours of a
theme that you choose. *Print (white)* saves ink; persistence gets darker colours then, so that it can be read on paper.
A spectrum can be exported only while it is computed: open the Spectrum panel and bring its tab to the front.

### PDF report

**Ctrl+P** makes a report with the picture of the screen, the settings, the measurements and, if they are switched on,
spectrum and decoded data. Enter a title, your name, the test object and notes. Paper is A4 or Letter.

- The spectrum is in the report only while it is computed: open the Spectrum panel and bring its tab to the front.
- The table of decoded data belongs to the chosen time range, which is the part that the picture shows. It has 500 rows at
  most; export the decoded data to get all of them.

## Presets

A preset stores the settings of all functions under a name. *Tools > Presets* applies one with a click; *Save settings as
preset* adds the present ones. *Manage presets* renames, deletes, imports and exports them.

The built-in presets leave probe, unit, names, colours, theme and device options as they are. Ctrl+Z takes a preset
back.

<!-- table: presets, generated by docs/make_tables.py -->

| Group | Preset | Use |
|---|---|---|
| General | Default | Factory settings of all functions, two channels at 1 V/div and 1 ms/div. |
| General | Probe compensation | Probe on the calibration output (2 V square wave, 1 kHz): turn the trimmer until the top is flat. |
| Analog | Audio | Line level audio on both channels with spectrum up to 20 kHz, level and distortion. |
| Analog | Mains | 50/60 Hz mains, 230 V or 120 V. Only with an isolated differential probe set up in the channel menu: the ground of the scope is mains earth. |
| Analog | Power supply ripple | AC part of a supply rail at high gain, triggered on the ripple; use a short ground spring at the probe. |
| Analog | Sensor, slow (roll) | Slowly changing voltage without trigger, 10 s across the screen, reduced noise. |
| Analog | Inrush, single shot | Waits for one event on CH1 and stops, with 20 % of the record before it. |
| Digital | Digital 5 V | Two 5 V logic signals (TTL, CMOS), level 2.5 V. |
| Digital | Digital 3.3 V | Two 3.3 V logic signals, level 1.65 V. |
| Digital | Digital 1.8 V | Two 1.8 V logic signals, level 0.9 V. |
| Digital | Clock jitter | Period and cycle-to-cycle jitter of a clock on CH1 over the whole record. |
| Digital | PWM and motor drive | PWM on CH1 with frequency, duty cycle and mean value. |
| Serial bus | UART | Serial port at logic level: TX on CH1, RX on CH2, baud rate detected. |
| Serial bus | RS-232 | Serial port with inverted RS-232 levels; needs a x10 probe for more than 5 V. |
| Serial bus | I2C | SCL on CH1 and SDA on CH2, up to 400 kbit/s; triggers when SDA falls. |
| Serial bus | SPI, clock and data | Clock on CH1 and data on CH2, mode 0; words are separated by pauses of the clock. |
| Serial bus | CAN | CAN_L or the TX pin of the transceiver on CH1, up to 500 kbit/s, bit rate detected. |
| Serial bus | LIN | LIN bus of a 12 V system on CH1; needs a x10 probe. |
| Serial bus | 1-Wire | 1-Wire bus at 5 V on CH1; triggers on the reset pulse. |
| Serial bus | Infrared remote (NEC) | Demodulated output of an infrared receiver on CH1. |
| Serial bus | WS2812 LEDs | Data line of addressable LEDs on CH1. |

<!-- end of table -->

## Calibration

The inputs show a few millivolts when nothing is connected, and their gain may be wrong by some percent. *Tools >
Calibration* measures both and corrects them by calculation. Let the scope warm up for 15 minutes first.

1. **Zero** needs no tools and takes about ten seconds. Connect **both** inputs to ground: plug shorting caps onto the
   sockets, or plug in the probes and clip each ground clip to the tip of its own probe. Press *Measure zero*, look at
   the table, press *Use these values*. The program warns if a voltage seems to be connected.
2. **Gain** is optional. Connect a steady DC voltage directly to the inputs, without a ×10 probe, measure it at the same
   time with a good multimeter and type its value. Suggested are 0.4 V, 0.8 V, 2 V and 4 V for the four ranges.
3. **Store and exchange**: the result is saved on this PC for this scope, by its serial number. *Take back* returns to the
   previous calibration, *Factory values* to those in the scope.

**Writing into the scope** is optional. The scope has a small memory that OpenHantek reads too, and the calibration then
moves with the scope to other PCs. The program saves the old content in a file first, reads back what it wrote, and can
restore every backup. It never touches the part of the memory that holds the USB identity.

**OpenHantek6022** files can be imported and exported.

![Result of the zero calibration](images/manual/calibration.png)

From the command line: `scopestudio-cli calibrate --offset`.

### Probe compensation

A ×10 probe has a small trimmer that has to be adjusted to the scope once. *Tools > Probe assistant* guides you:

1. Hold the tip to the test terminal of the scope and clip the ground to the terminal beside it. Set the probe to ×10.
2. Turn the trimmer in the probe or in its plug with the small plastic screwdriver, a few degrees at a time.
3. The pointer shows how much the corner after the edge is too low or too high, and the text whether you turn the right
   way. *Good* is the green range.

The assistant restores your settings when it is closed. A wrongly adjusted probe falsifies every signal above some
kilohertz, also their amplitude.

![The probe assistant](images/manual/probe.png)

### Test output

The test terminal gives a square wave of about 0 to 2 V. Its frequency is set under *Preferences > Device > Calibration
output*, from 32 Hz to 100 kHz. Not every frequency is possible; the program shows the real one. The edges jitter by
about a quarter of a microsecond, so it is no clock for precise measurements.

## Automation

There are three ways to control the program from outside. All of them work with the demo device too.

### Command line

`scopestudio-cli` measures without a window. In the installed program the file is `ScopeStudio6022-cli.exe` in the
program folder.

```
scopestudio-cli list devices
scopestudio-cli measure freq vpp CH2.duty_pos --autoset
scopestudio-cli capture -o trace.csv --set ch1.volts_per_div=500m --timeout 30
scopestudio-cli decode uart --option baud=9600
scopestudio-cli record -o long.s6rec --duration 10min --rate 1M
scopestudio-cli convert long.s6rec part.wav --start 1.5 --stop 2.5
```

`--demo` uses the demo device, `--scenario "CAN bus"` one of its examples. `--start` and `--stop` choose the time range, also
of the picture in a PDF report; the other pages of the report describe the whole record. `scopestudio-cli COMMAND --help`
explains every command.

`--settings FILE` takes the settings from a session, an exported file or a JSON file. A JSON file may hold only some
settings, for example `{"ch1": {"probe": 10}}`; the others keep their defaults. A wrong name or value is an error, and
nothing is changed.

The exit code is 0 for success, 1 for an error, 2 for wrong arguments and 3 if no trigger came. An unknown name of a preset,
protocol, trace or scenario is a wrong argument.

The program itself also has options: `--demo`, `--theme`, `--safe-mode`, `--reset`, `--self-test FILE`.

### Python scripts

*Tools > Script console* is an editor with a run button, examples and a searchable reference. The object `scope` is the
oscilloscope:

```python
scope.autoset()
scope.capture(timeout=5)
print("Frequency:", scope.measure("freq", "CH1"), "Hz")
```

A script is a program with all your rights. Only run scripts that you wrote or understand. Everything else is in
[Scripting with Python](SCRIPTING.md).

### SCPI server

Other programs (LabVIEW, MATLAB, PyVISA, your own) can control the scope with SCPI commands over TCP. Switch it on under
*Preferences > Automation*. It listens on this PC only, port 5025. If you allow connections from other computers,
everybody in that network can control the scope: there is no password. All commands are in
[Remote control with SCPI](SCPI.md).

## Preferences

*Tools > Preferences* (Ctrl+,). Changes take effect at once.

| Page | Content |
|---|---|
| General | Show the welcome window again; restore the original preferences |
| Display | Theme, text size from 90 to 175 %, colours of the traces |
| Device | Frequency of the test output, streaming, 48 MS/s, AC/DC modification, USB transfers |
| Files | Folder for exports; shows the other folders |
| Automation | SCPI server |

**Streaming.** *Automatic* transfers without gaps up to 24 MS/s and in blocks above. *Continuous* never uses blocks.
*Blocks* always does: that helps if the USB port loses samples, because every block is complete in itself.

**USB transfer size and queued transfers** should stay on automatic. If the link quality is below 100 %, try more queued
transfers.

The program sends nothing to the internet and does not look for updates.

## Demo signals

*Tools > Demo signals* has ready-made examples. Each one sets the signals and the scope. If a real scope is connected, the
program asks before it releases it. Your own settings come back when you connect the scope again, see [Whose settings are in
use](#whose-settings-are-in-use). *Tools > Demo signal generator* combines your own signals.

<!-- table: scenarios, generated by docs/make_tables.py -->

| Group | Example | Shows |
|---|---|---|
| Basics | Probe compensation | The scope's own test signal seen through a slightly overcompensated probe. |
| Basics | RC low pass | Input and output of an RC low pass at its corner frequency: -3 dB and -45 degrees. |
| Basics | Noisy sine | A small sine in noise, averaged 16 times. HF reject keeps the trigger stable. |
| Basics | Clipped sine | 14 V peak-peak do not fit the ±5 V input. The marked zones show what the ADC cannot see. |
| Basics | RC charging | Capacitor voltage with a time constant of 1 ms, ready for the time cursors. |
| Basics | Ringing edge | A square wave with 30 % overshoot that rings at 2 MHz. |
| Basics | Equivalent-time sampling | The edges of a 1 MHz square are rebuilt from many periods, finer than 24 MS/s can sample them. |
| Signals | AM transmitter | 100 kHz carrier, 80 % modulated with 1 kHz. |
| Signals | Audio two-tone | 19 kHz and 20 kHz with intermodulation at -40 dBc. The products show up in the spectrum. |
| Signals | Distorted sine | 1 kHz with 1 % second, 0.5 % third and 0.2 % fifth harmonic: THD is 1.14 %. |
| Signals | Frequency sweep | 100 Hz to 10 kHz in 100 ms, for the spectrogram. |
| Signals | Music | Plucked notes, an ordinary audio signal in roll mode. |
| Signals | ECG | Heart beat at 72 per minute in roll mode. |
| Trigger | Rare glitch | One 200 ns spike in 1000 clock pulses. The pulse-width trigger catches every one. |
| Trigger | Runt pulses | One pulse in 100 reaches only 45 % of its height. |
| Trigger | Missing pulse | One pulse in 100 is missing. The timeout trigger reports the long pause. |
| Trigger | Slow edge | One edge in 100 takes 25 µs. The slope trigger measures the time between two levels. |
| Trigger | PRBS eye | Random data at 1 Mbit/s with 2 % jitter. Persistence shows the eye, the jitter window measures it. |
| Trigger | PAL video | Composite video with grey bars. The diagonal line moves from line to line. |
| Trigger | NTSC video | Composite video with grey bars, triggered at the vertical sync of the first field. |
| Power | Mains power | 230 V through a 200:1 probe and the current of a motor with a rectifier next to it. |
| Power | Switching transistor | Drain voltage (x100 probe) and current (1 A/V). Both overlap at the edges: switching loss. |
| Power | PWM motor drive | 20 kHz pulses whose width follows a 50 Hz sine. |
| Power | Lissajous | Frequency ratio 2:3 in XY mode. |
| Power | Zener diode curve | Component tester: voltage in X, current through 1 kOhm in Y. |
| Power | Transistor curves | Collector current against collector voltage for five base currents. |
| Serial buses | UART 115200 | Text at 115200 Bd, 8N1. |
| Serial buses | UART parity error | The last character has a wrong parity bit. The serial trigger waits for it. |
| Serial buses | I2C sensor | A temperature sensor at address 0x48 with clock stretching, then a device that does not answer. |
| Serial buses | SPI flash | Clock and data in mode 0. The pause between messages separates the frames. |
| Serial buses | CAN bus | Standard, extended and remote frames at 500 kbit/s on CAN_H and CAN_L. |
| Serial buses | LIN bus | A LIN 2.x frame at 19200 Bd on a 12 V bus, seen through a x10 probe. |
| Serial buses | 1-Wire thermometer | A DS18B20 answers with its serial number and its temperature. |
| Serial buses | DMX512 | Stage lighting data for 24 channels; the trigger looks for the break. |
| Serial buses | MIDI | Notes from a keyboard at 31250 Bd. |
| Serial buses | Modbus RTU | Request and reply at 19200 Bd, 8E1. |
| Serial buses | SENT pressure sensor | Two 12-bit values per message with 3 µs ticks; the trigger looks for the 56-tick sync pulse. |
| Serial buses | Infrared remote (NEC) | One key press and a repeat code at the output of an infrared receiver. |
| Serial buses | Infrared remote (RC-5) | 14 Manchester bits at the output of an infrared receiver. |
| Serial buses | WS2812 LED strip | Colours for eight LEDs. |
| Serial buses | Manchester data | Self-clocking data at 100 kbit/s after a preamble. |
| Serial buses | I2S audio | Bit clock and data of a 16-bit stereo stream. |
| Serial buses | Quadrature encoder | A shaft that turns to and fro. The decoder counts the position. |
| Serial buses | PS/2 keyboard | Keys A and B are pressed and released. |
| Serial buses | DALI lighting | Forward and backward frame on a 16 V bus, seen through a x10 probe. |
| Serial buses | DCC model railway | Speed command for locomotive 3 on the rails, seen through a x10 probe. |

<!-- end of table -->

## Troubleshooting

### The scope is not found

| Symptom | Cause | Remedy |
|---|---|---|
| *No oscilloscope is connected*, LED off | No power, cable only for charging, port switched off | Original cable, another port of the PC, no hub |
| The scope is found, but *Windows has no WinUSB driver for it* | Driver not set up, or replaced by the one from Hantek | *Help > USB driver assistant > Set up the USB driver* |
| The program says for a long time that Windows is setting up the scope | Windows installs the driver for the second USB identity, or this driver is missing | Wait up to a minute. After that the program says what is missing |
| It works, then Windows installs something and the scope is gone | The second USB identity has another driver | Run the driver assistant again while the scope is connected |
| *Windows refused the signature of the driver package* | Windows for ARM, S mode, company policy | [Assign the driver by hand](#assigning-the-driver-by-hand) |
| *In use by another program* | OpenHantek or the program from Hantek is running | Close it. Only one program can use the scope |
| *A USB chip of the type used in the scope is connected* | The memory of the scope has lost the USB identity | This program cannot repair it. The tools of the project [Hantek6022API](https://github.com/Ho-Ro/Hantek6022API) can load the firmware and write the identity again |
| *The driver setup is already running* | A question from Windows waits behind another window | Answer it. Do not start the setup from two windows of the program at the same time |
| The scope does not connect by itself | It was released with *Disconnect* | Press *Connect* or *Run* |
| Nothing happens after the PC has slept | The connection is dead, although Windows still lists the scope | Press the button once more: the first request makes the program connect again. If that does not help, unplug the scope and plug it in again |
| The scope disappears from time to time | Loose plug, weak port, power saving | Plug it directly into the PC, switch off USB power saving in the Windows power options |

### Windows warns about the program

*Windows protected your PC* appears because the setup has no purchased signature. It says nothing about the content.
Download it only from the project page and compare the SHA-256 sum. If your virus scanner removes files, restore them and
report it.

### The picture is wrong

| Symptom | Cause | Remedy |
|---|---|---|
| The trace runs through | Level outside of the signal, wrong source | *Level 50 %* (Ctrl+T), check the source, *Normal* instead of *Auto* |
| *Waiting*, no picture | No event in the modes Normal or Single | Force (T) to see the signal, then set the level |
| It triggers on noise | Hysteresis too small | *HF reject* or *Noise reject*, more hysteresis |
| Several positions on top of each other | Several events per period or burst | Set a hold-off, or use another trigger type |
| Flat line at 0 V | GND coupling, wrong channel, probe not connected | Test the probe at the test terminal of the scope |
| Hum of 50 or 60 Hz | Open ground clip, open input | Connect the ground clip |
| Thick trace | Noise of the 8-bit converter | Smaller range, *High resolution*, *Average*, low pass filter |
| *CLIP* | Voltage above the input range | More volts per division, ×10 probe |
| Reading wrong by a factor of 10 | Probe switch and probe factor differ | Set both to the same value |
| Settings differ from what you left | Demo signals or a file are on display | Press *Run* or connect the scope, see [Whose settings are in use](#whose-settings-are-in-use) |
| Rounded or peaked corners | Probe not compensated | [Probe compensation](#probe-compensation) |
| A slow wave where a fast signal should be | Aliasing: the sample rate is too low | Faster time base, or *Peak detect*; compare at two sample rates |
| Amplitude of a fast signal too low | Bandwidth of scope and probe (×1: only a few MHz) | ×10 probe; above 20 MHz this scope is not suited |

### Samples are missing

The converter does not notice when the PC fetches the samples too late; they are simply gone. The program compares the
number of received samples with the time and shows the **link quality** in the status bar, with a lamp: green from
98.5 %, yellow from 90 %, red below. *dropped* counts interruptions that were noticed.

If the lamp is not green:

1. Plug the scope directly into the PC, not into a hub. Try another port, also one of the other type (USB 2 or USB 3).
2. Choose a lower sample rate, or one channel instead of two.
3. Close other programs that use USB: cameras, sound interfaces, disks.
4. *Preferences > Device > Streaming > Blocks*.
5. Look at *RAW_IO* in *Tools > Connect or change scope > Details*. It has to be *on* in Windows.

*PC busy* is something else: all samples arrive, but the computer is too slow to search them all for triggers. Close
panels that you do not need, or choose a shorter record.

### The program itself

| Symptom | Remedy |
|---|---|
| It does not start after a change of settings | Start it with `--safe-mode` (ignores saved settings) or `--reset` (puts them aside; presets and calibration stay) |
| The window or a panel is gone | *View > Reset layout* |
| Text too small | *Preferences > Display > Text size* |
| No sound for the frequency response | Choose the output in the panel, *Find outputs again*, check the volume of Windows |
| An error window appears | *Copy details* and report it. The program goes on |

**Checking the installation.** `ScopeStudio6022-cli.exe self-test report.json` tests all parts of the program without a
scope in less than a minute.

### Limits of the program

The limits of the scope itself are in the chapters [Safety](#safety), [Running and triggering](#running-and-triggering),
[Vertical](#vertical) and [Horizontal](#horizontal). These are the limits of the program:

- One scope at a time, with two channels. The logic inputs of the 6022BL are not used.
- A record has 16 million samples per channel at most. Use the [recorder](#recording-and-logging) for more.
- The history keeps 256 MB, and no records in roll mode. Old records cannot get rid of a filter or coupling that they
  were taken with.
- What you change while demo signals are in use is not saved, except in a preset.
- If the PC wakes up from sleep and Windows still lists the scope, the program finds out only at the next request that the
  connection is dead. You may have to press a button like *Auto set* twice.
- If the driver for the second USB identity is missing, the program reports it only after a minute, because Windows can
  need that long to install it.
- The driver setup is protected against a second start inside the program, but not against a second copy of the program.
- Scripts in the installed program can import NumPy, SciPy and only a part of the standard library of Python.
- Text files of the original program from Hantek are read by their description; no example was available.

## Untested on real hardware

The program was developed without access to a physical 6022BE. The driver was checked against the source code of the
firmware and against two software models of the chip that were written independently of each other.

**Confirmed on one real 6022BE**, by its owner in December 2026 with version 1.0.3: the scope connects on Windows, the firmware
starts, and *Auto set* shows the 1 kHz test signal correctly. Versions before 1.0.3 could not connect to it.

**Tested automatically**, on virtual machines with Windows Server 2022 and Windows Server 2025 (build 26100, the same
generation as Windows 11 24H2): the installation, the installation and removal of the driver package, the self-test of the
installed program with its demo device, and the removal of the program. On Windows Server 2022 also that Windows
chooses WinUSB for all USB IDs, with stand-in devices that have nothing of a scope but the ID.

**Not proven**:

- that it works with every 6022BE, and with a 6022BL or DSO-2020 at all,
- that Windows PCs receive 24 MB per second without gaps, for hours,
- the accuracy of voltage and time on a real scope,
- Windows 10 and Windows 11 as they are installed on PCs, and Windows for ARM,
- the first installation of the driver on many different PCs, and how long Windows needs for it,
- behaviour with damaged cables, hubs and special USB controllers.

You can check it yourself:

1. *Tools > Connect or change scope > Details*: speed 480 Mbit/s, RAW_IO on, link quality 100 %, gaps 0, also after
   some minutes at 24 MS/s with one channel and 12 MS/s with two.
2. Connect the probe to the test terminal: 1 kHz, 0 to 2 V.
3. Compare a battery with a multimeter, after the zero calibration.

Please report the result, also if everything works: *Copy report* on the Details page, then open an issue at
[github.com/1rdscorp/oscilloscope/issues](https://github.com/1rdscorp/oscilloscope/issues). The report contains the serial
number of the scope and versions of Windows and the program; remove what you do not want to publish. A longer list for
testers is in [Testing](TESTING.md).

## Glossary

| Term | Meaning |
|---|---|
| Aliasing | A signal above half the sample rate appears as a slower one |
| Bandwidth | Frequency at which a sine is shown with 71 % of its amplitude |
| Clipping | The converter is at its limit and cuts the signal off |
| Coupling | How the DC part of a signal is treated |
| Crest factor | Peak value divided by RMS value; 1.41 for a sine |
| Division (div) | One square of the grid |
| Duty cycle | Share of the period in which the signal is high |
| Effective bits | Resolution that remains after noise is taken into account |
| ETS | Equivalent-time sampling: many records of a repetitive signal make one with finer steps |
| Firmware | Program in the USB chip of the scope. It is loaded after every power-up and is lost when unplugged |
| Gate | Part of the record that is measured, or the time over which the counter counts |
| Ground clip | Reference of the probe. Connected to the PC and to protective earth |
| Hold-off | Time after a trigger event in which others are ignored |
| Hysteresis | Distance by which the signal has to leave the trigger level before it can trigger again |
| Jitter | Deviation of edges from their ideal time |
| kS, MS | Thousand, million samples |
| MS/s | Million samples per second |
| Phosphor, persistence | Old traces fade slowly, as on the screen of an old oscilloscope |
| Pre-trigger | The part of the record before the trigger event |
| RAW_IO | Option of WinUSB that lets the PC queue transfers without pauses |
| RBW | Resolution bandwidth: smallest distance of two lines in the spectrum |
| Record | The samples that belong to one trigger event |
| Roll mode | The trace moves continuously to the left, without trigger |
| Runt | Pulse that does not reach the full height |
| σ | Standard deviation |
| Stream | The continuous flow of samples from the scope |
| Trigger | Event that decides where a record begins |
| WinUSB | Driver for USB devices that is part of Windows |

## About this program

Scope Studio 6022 is free software under the GNU General Public License, version 3 or later. You may use, study, share and
change it. There is no warranty. *Help > About* shows version, licence and the versions of all components; *Copy system
info* is useful for a bug report.

The firmware for the scope comes from the Hantek6022API project. Knowledge about the protocol comes from OpenHantek6022,
Hantek6022API and sigrok. All components and their licences are listed under *Help > About > Third-party components*. The
packages for Windows have the complete licence texts and the addresses of the source code in the folder `licenses` of the
program folder.

Hantek is a trademark of its owner. This project is not affiliated with Hantek.

Project page: [github.com/1rdscorp/oscilloscope](https://github.com/1rdscorp/oscilloscope)
