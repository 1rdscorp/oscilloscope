# SPDX-License-Identifier: GPL-3.0-or-later
"""Digital phosphor: an intensity map that accumulates many traces and fades.

Every trace is drawn as a connected line.  Within a pixel column the beam spends its time
on the rows it passes, so slow parts are bright and steep edges dim, as on an analog tube.
Only two numbers per line segment are stored (where it starts and ends in its column, a
difference array); the running sum that yields the picture is taken once per displayed
image.  That makes adding a trace cheap and independent of the height of the map.
"""

from __future__ import annotations

import math

import numpy as np

_LEVELS = 256
_MAX_XY_POINTS = 1 << 21
_GOLDEN = 0.6180339887498949


# --------------------------------------------------------------------------------------
# Palettes
# --------------------------------------------------------------------------------------


def _ramp(*stops: tuple[float, int, int, int]) -> np.ndarray:
    """RGBA table from (position, r, g, b) stops; entry 0 is transparent."""
    at = np.linspace(0, 1, _LEVELS)
    position = [s[0] for s in stops]
    table = np.empty((_LEVELS, 4), dtype=np.uint8)
    for c in range(3):
        table[:, c] = np.round(np.interp(at, position, [s[c + 1] for s in stops]))
    # Faint traces blend with whatever background the plot has.
    table[:, 3] = np.round(64 + 191 * np.clip(at * 4, 0, 1))
    table[0, 3] = 0
    table.setflags(write=False)
    return table


#: Palette name -> 256 RGBA colours (straight alpha) for intensity 0 ... 1.
PALETTES: dict[str, np.ndarray] = {
    "heat": _ramp((0, 40, 0, 0), (0.35, 200, 20, 0), (0.7, 255, 170, 0), (0.9, 255, 240, 90), (1, 255, 255, 255)),
    "viridis": _ramp(
        (0, 68, 1, 84), (0.125, 71, 44, 122), (0.25, 59, 81, 139), (0.375, 44, 113, 142), (0.5, 33, 144, 141),
        (0.625, 39, 173, 129), (0.75, 92, 200, 99), (0.875, 170, 220, 50), (1, 253, 231, 37),
    ),
    "spectral": _ramp(
        (0, 30, 30, 140), (0.2, 0, 90, 255), (0.4, 0, 220, 220), (0.6, 40, 220, 40), (0.8, 250, 230, 0), (1, 255, 30, 0)
    ),
    "green": _ramp((0, 0, 30, 10), (0.5, 20, 170, 70), (0.85, 90, 255, 130), (1, 225, 255, 230)),
    "amber": _ramp((0, 40, 15, 0), (0.5, 200, 110, 0), (0.85, 255, 190, 60), (1, 255, 245, 220)),
    "gray": _ramp((0, 20, 20, 20), (1, 255, 255, 255)),
}  # fmt: skip


def color_palette(color: str | tuple[int, int, int]) -> np.ndarray:
    """Ramp from a dark to a bright shade of a channel colour, ``"#RRGGBB"`` or RGB."""
    if isinstance(color, str):
        text = color.lstrip("#")
        if len(text) != 6:
            raise ValueError(f"not a colour: {color!r}")
        r, g, b = (int(text[i : i + 2], 16) for i in (0, 2, 4))
    else:
        r, g, b = color

    def mix(factor: float, white: float) -> tuple[int, int, int]:
        return tuple(round(c * factor * (1 - white) + 255 * white) for c in (r, g, b))

    return _ramp((0, *mix(0.15, 0)), (0.75, *mix(1, 0)), (1, *mix(1, 0.6)))


# --------------------------------------------------------------------------------------
# Map
# --------------------------------------------------------------------------------------


class PersistenceMap:
    """Intensity map of ``width`` x ``height`` pixels over a rectangle of plot coordinates.

    ``time_constant`` is the time in seconds after which a trace has faded to 1/e;
    ``math.inf`` never fades.  Fading happens in :meth:`decay`, which the caller invokes
    with the time that passed.  ``slew_dimming`` 1 is the physical intensity (a line that
    crosses 100 rows is 100 times dimmer), 0 draws every line equally bright; the default
    keeps edges visible.

    Not thread-safe: add traces and take images on one thread.
    """

    def __init__(
        self,
        width: int = 1000,
        height: int = 640,
        *,
        time_constant: float = 1.0,
        palette: str | np.ndarray = "heat",
        slew_dimming: float = 0.5,
    ) -> None:
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.time_constant = time_constant
        self.palette = palette
        self.slew_dimming = min(max(slew_dimming, 0.0), 1.0)
        self.logarithmic = True
        self._x_range = (0.0, float(self.width))
        self._y_range = (0.0, float(self.height))
        # One extra row takes the end marks of lines that reach the bottom.
        self._diff = np.zeros((self.height + 1) * self.width)
        self._gain = 1.0  # stored values times this are the real ones; makes decay free
        self._reference = 0.0  # intensity shown at full brightness
        self._changed = False
        self.traces = 0

    @property
    def palette(self) -> np.ndarray:
        """256 x 4 RGBA lookup table; assign a name of :data:`PALETTES` or a table."""
        return self._palette

    @palette.setter
    def palette(self, value: str | np.ndarray) -> None:
        table = (
            PALETTES.get(value, PALETTES["heat"]) if isinstance(value, str) else np.asarray(value, np.uint8)
        )
        if table.shape != (_LEVELS, 4):
            raise ValueError("a palette has 256 rows of RGBA")
        self._palette = table

    def set_view(self, x_range: tuple[float, float], y_range: tuple[float, float]) -> None:
        """Plot coordinates of the map's edges; a change clears the map."""
        view = (float(x_range[0]), float(x_range[1])), (float(y_range[0]), float(y_range[1]))
        if not all(math.isfinite(a) and math.isfinite(b) and b > a for a, b in view):
            raise ValueError("a range needs a lower and a higher end")
        if view != (self._x_range, self._y_range):
            self._x_range, self._y_range = view
            self.clear()

    @property
    def view(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return self._x_range, self._y_range

    def resize(self, width: int, height: int) -> None:
        """Change the pixel size; a change clears the map."""
        width, height = max(1, int(width)), max(1, int(height))
        if (width, height) != (self.width, self.height):
            self.width, self.height = width, height
            self._diff = np.zeros((height + 1) * width)
            self.clear()

    def clear(self) -> None:
        self._diff.fill(0.0)
        self._gain = 1.0
        self._reference = 0.0
        self._changed = False
        self.traces = 0

    # ---------------------------------------------------------------- accumulation

    def add(self, xs: np.ndarray, ys: np.ndarray, weight: float = 1.0) -> None:
        """Draw one trace given in plot coordinates.

        Ascending ``xs`` is a waveform: a horizontal line adds ``weight`` to each pixel.
        Any other order (XY mode) draws the path with equal time per segment.  NaN breaks
        the line.
        """
        x0, x1 = self._x_range
        y0, y1 = self._y_range
        x = (np.asarray(xs, dtype=np.float64) - x0) * (self.width / (x1 - x0))
        y = (y1 - np.asarray(ys, dtype=np.float64)) * (self.height / (y1 - y0))
        if len(x) != len(y):
            raise ValueError("xs and ys must have the same length")
        self.traces += 1
        if len(x) == 0:
            return
        if len(x) == 1:
            x, y = np.array([x[0], x[0] + 1.0]), np.repeat(y, 2)
        # Far outside values would overflow the integer rows.
        np.clip(y, -1e6, 1e6, out=y)
        if np.all(x[1:] >= x[:-1]):
            self._add_waveform(x, y, weight)
        else:
            self._add_path(x, y, weight)
        self._changed = True

    def _add_waveform(self, x: np.ndarray, y: np.ndarray, weight: float) -> None:
        # Keep the parts that touch the map, including the neighbours outside.
        i0 = max(int(np.searchsorted(x, 0.0, side="right")) - 1, 0)
        i1 = int(np.searchsorted(x, float(self.width), side="left")) + 1
        x, y = x[i0:i1], y[i0:i1]
        if len(x) < 2:
            return
        x, y = self._thin(x, y)
        # Split at the column borders so that each piece lies within one column.
        borders = np.arange(
            math.ceil(max(x[0], 0.0)), math.floor(min(x[-1], self.width)) + 1, dtype=np.float64
        )
        at = np.searchsorted(x, borders)
        px, py = np.insert(x, at, borders), np.insert(y, at, np.interp(borders, x, y))
        dwell = np.diff(px)
        column = np.floor(0.5 * (px[1:] + px[:-1])).astype(np.int64)
        self._deposit(column, py[:-1], py[1:], dwell * weight)

    def _thin(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Replace very dense data by the extremes of short groups, in time order."""
        group = len(x) // (32 * self.width)
        if group < 2:
            return x, y
        n = len(x) // group * group
        block = y[:n].reshape(-1, group)
        rows = np.arange(len(block))
        low, high = block.argmin(axis=1), block.argmax(axis=1)
        first, second = np.minimum(low, high), np.maximum(low, high)
        index = np.stack([rows * group + first, rows * group + second], axis=1).ravel()
        index = np.concatenate([[0], index, [len(x) - 1]])
        return x[index], y[index]

    def _add_path(self, x: np.ndarray, y: np.ndarray, weight: float) -> None:
        """Lines in any direction, stepped at one point per pixel.

        If that makes more than about 2 million points, all lines get fewer and brighter ones,
        at other places in every line, so that a figure drawn over and over has no gaps.
        """
        good = np.isfinite(x) & np.isfinite(y)
        both = np.flatnonzero(good[1:] & good[:-1])
        x = np.clip(x, -1e6, 1e6)
        ax, ay, bx, by = x[both], y[both], x[both + 1], y[both + 1]
        visible = (np.maximum(ax, bx) >= 0) & (np.minimum(ax, bx) < self.width)
        visible &= (np.maximum(ay, by) >= 0) & (np.minimum(ay, by) < self.height)
        ax, ay, bx, by = ax[visible], ay[visible], bx[visible], by[visible]
        if len(ax) == 0:
            return
        steps = np.ceil(np.maximum(np.abs(bx - ax), np.abs(by - ay))).astype(np.int64)
        longest = max(1, _MAX_XY_POINTS // len(ax))
        np.clip(steps, 1, max(longest, 2 * max(self.width, self.height)), out=steps)
        amount = weight / steps**self.slew_dimming
        offset = np.full(len(steps), 0.5)
        total = int(steps.sum())
        if total > _MAX_XY_POINTS:
            fewer = np.maximum(steps * (_MAX_XY_POINTS / total), 1.0).astype(np.int64)
            amount *= steps / fewer
            steps = fewer
            offset = (np.arange(len(steps)) * _GOLDEN) % 1.0
        offset -= np.cumsum(steps) - steps
        segment = np.repeat(np.arange(len(steps)), steps)
        share = (np.arange(len(segment)) + offset[segment]) / steps[segment]
        px = ax[segment] + (bx - ax)[segment] * share
        py = ay[segment] + (by - ay)[segment] * share
        self._deposit(np.floor(px).astype(np.int64), py, py, amount[segment])

    def _deposit(self, column: np.ndarray, ya: np.ndarray, yb: np.ndarray, amount: np.ndarray) -> None:
        """Vertical strokes from ``ya`` to ``yb`` in ``column``."""
        low, high = np.minimum(ya, yb), np.maximum(ya, yb)
        with np.errstate(invalid="ignore"):
            visible = (column >= 0) & (column < self.width) & (high >= 0) & (low < self.height) & (amount > 0)
        if not visible.all():
            column, low, high, amount = column[visible], low[visible], high[visible], amount[visible]
        top = np.floor(low).astype(np.int64)
        bottom = np.floor(high).astype(np.int64)
        value = amount / (self._gain * (bottom - top + 1.0) ** self.slew_dimming)
        np.maximum(top, 0, out=top)
        np.minimum(bottom, self.height - 1, out=bottom)
        np.add.at(self._diff, top * self.width + column, value)
        np.add.at(self._diff, (bottom + 1) * self.width + column, -value)

    def decay(self, dt: float) -> None:
        """Let ``dt`` seconds pass."""
        if dt <= 0 or not 0 < self.time_constant < math.inf:
            return
        self._gain *= math.exp(-dt / self.time_constant)
        if self._gain < 1e-6:
            self._diff *= self._gain
            self._diff[np.abs(self._diff) < 1e-30] = 0.0  # denormal numbers are slow
            self._gain = 1.0

    # ---------------------------------------------------------------- picture

    @property
    def density(self) -> np.ndarray:
        """Accumulated intensity in traces, float32 (height, width), row 0 at the top."""
        grid = np.cumsum(self._diff.reshape(self.height + 1, self.width)[:-1], axis=0)
        peak = grid.max()
        # Rounding leaves residues where equal amounts were added and removed.
        grid[grid < 1e-9 * peak] = 0.0
        return (grid * self._gain).astype(np.float32)

    def normalised(self, logarithmic: bool | None = None) -> np.ndarray:
        """Intensity 0 ... 1.  Full scale follows the peak while traces arrive, then stays,
        so that the picture fades out when the signal stops."""
        grid = self.density
        if self._changed:
            self._reference = float(grid.max())
            self._changed = False
        if self._reference <= 0:
            return np.zeros_like(grid)
        np.minimum(grid / self._reference, 1.0, out=grid)
        if self.logarithmic if logarithmic is None else logarithmic:
            # Relative to one trace, so that a single glitch among thousands of traces shows.
            span = max(self._reference, 30.0)
            grid *= span
            return np.log1p(grid, out=grid) / np.float32(math.log1p(span))
        return grid

    def to_rgba(
        self,
        palette: str | np.ndarray | None = None,
        *,
        logarithmic: bool | None = None,
        intensity: float = 1.0,
    ) -> np.ndarray:
        """uint8 (height, width, 4) with straight alpha, C-contiguous, row 0 at the top.

        ``intensity`` below 1 dims and above 1 brightens the picture.
        """
        if palette is None:
            table = self._palette
        else:
            table = PALETTES.get(palette, PALETTES["heat"]) if isinstance(palette, str) else palette
        level = self.normalised(logarithmic)
        level *= intensity * (_LEVELS - 1)
        index = np.minimum(level + 0.5, _LEVELS - 1).astype(np.uint8)
        packed = np.ascontiguousarray(table).view(np.uint32).ravel()
        return packed[index].view(np.uint8).reshape(self.height, self.width, 4)

    @property
    def image(self) -> np.ndarray:
        """:meth:`to_rgba` with the current settings."""
        return self.to_rgba()
