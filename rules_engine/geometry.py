r"""Canonical hex geometry for S24 / Map 28.

ONE place defines where a tile is and what shape it has.  Rendering, hit
testing, selection outlines, highlight overlays, tower coverage, teleport
endpoints, team markers and labels all derive from this module, so a tile can
never be drawn in one place and clicked in another.

World space == reference-image pixel space (`Map28_HD_transparent.png`).
The lattice comes from canonical/map.json -> image_registration, which is
*measured from the artwork* by `tools.measure_registration`:

    x0=76  y0=48  dx=113  dy=88  stagger=43

Registration, not self-consistency
----------------------------------
Those numbers are anchored on the four isolated corner islands the client
configures at (1,1) (1,60) (60,1) (60,60) -- the only tiles in rows/columns 1
and 60 -- whose pixel bounding boxes can be read with no lattice assumption at
all.  `dx`, `dy` and `stagger` fall straight out of the differences between
them, `x0` out of the sprite's horizontal symmetry, `y0` out of the mid-point of
its grass top face (which measures exactly `dy` = 88 px tall on all four).
`dx`/`dy`/`stagger` independently equal the client's own layout component
(NinkaiEnseiMap HorizontalGap 113 / ColumnGap 88 / VerticalGap 43).

This module being self-consistent proves nothing about whether it sits on the
artwork; the registration test suite (tests/test_registration.py) is what pins
that, and it uses anchor pixels recorded independently of this code.

Cell shape
----------
Columns are spaced `dx` apart, rows `dy` apart, and even columns are pushed
down by `stagger`.  The drawn cell is flat-topped with points left and right:

        (cx-dx/3, cy-dy/2) ---- (cx+dx/3, cy-dy/2)
       /                                          \
  (cx-2dx/3, cy)                              (cx+2dx/3, cy)
       \                                          /
        (cx-dx/3, cy+dy/2) ---- (cx+dx/3, cy+dy/2)

so the cell is 150.7 x 88 -- much wider than it is tall.  Any overlay sized
from `dx` alone overflows the cell vertically; use `polygon()`.

The client's `stagger` is 43, not dy/2 = 44, so the lattice is 1 px off a
perfect hexagonal tiling: along the four sloped edges there are 1 px-wide
slivers claimed by two cells or by none.  That is the game's own layout, not a
fitting error, so it is preserved rather than rounded away; `tile_at` resolves
those slivers by nearest centre so the hit test stays total and single-valued.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class HexLattice:
    """Grid-id -> world position, and the cell polygon."""
    x0: float
    y0: float
    dx: float
    dy: float
    stagger: float

    # ---- lattice ------------------------------------------------------
    def centre(self, tile_id: int) -> tuple[float, float]:
        row, col = divmod(tile_id, 100)
        return self.centre_rc(row, col)

    def centre_rc(self, row: int, col: int) -> tuple[float, float]:
        x = self.x0 + (col - 1) * self.dx
        y = self.y0 + (row - 1) * self.dy + (self.stagger if col % 2 == 0 else 0.0)
        return x, y

    # ---- cell shape ---------------------------------------------------
    @property
    def half_width(self) -> float:
        """Centre to the left/right point of the hexagon."""
        return 2.0 * self.dx / 3.0

    @property
    def half_height(self) -> float:
        """Centre to the flat top/bottom edge."""
        return self.dy / 2.0

    @property
    def shoulder(self) -> float:
        """Half-length of the flat top/bottom edge."""
        return self.dx / 3.0

    def polygon(self, tile_id: int, shrink: float = 1.0) -> list[tuple[float, float]]:
        """The tile's hexagon in world space, optionally scaled about its centre."""
        cx, cy = self.centre(tile_id)
        return self.polygon_at(cx, cy, shrink)

    def polygon_at(self, cx: float, cy: float, shrink: float = 1.0) -> list[tuple[float, float]]:
        hw = self.half_width * shrink
        hh = self.half_height * shrink
        sh = self.shoulder * shrink
        return [
            (cx + hw, cy),
            (cx + sh, cy - hh),
            (cx - sh, cy - hh),
            (cx - hw, cy),
            (cx - sh, cy + hh),
            (cx + sh, cy + hh),
        ]

    def contains(self, tile_id: int, wx: float, wy: float) -> bool:
        cx, cy = self.centre(tile_id)
        return self.contains_at(cx, cy, wx, wy)

    def contains_at(self, cx: float, cy: float, wx: float, wy: float) -> bool:
        """Point-in-hexagon for this lattice's flat-top cell."""
        px = abs(wx - cx)
        py = abs(wy - cy)
        if py > self.half_height or px > self.half_width:
            return False
        # the slanted edge runs from (shoulder, half_height) to (half_width, 0)
        run = self.half_width - self.shoulder
        if px <= self.shoulder:
            return True
        return py <= self.half_height * (1.0 - (px - self.shoulder) / run)

    # ---- inverse ------------------------------------------------------
    def candidates(self, wx: float, wy: float, rows: int = 60, cols: int = 60):
        """The few lattice cells that could contain (wx, wy)."""
        col = int(round((wx - self.x0) / self.dx)) + 1
        for c in (col - 1, col, col + 1):
            if not 1 <= c <= cols:
                continue
            stag = self.stagger if c % 2 == 0 else 0.0
            row = int(round((wy - self.y0 - stag) / self.dy)) + 1
            for r in (row - 1, row, row + 1):
                if 1 <= r <= rows:
                    yield r * 100 + c

    def tile_at(self, wx: float, wy: float, exists=None) -> int | None:
        """Exact hit test.  `exists(tile_id)` filters to real tiles.

        A point inside exactly one cell resolves to it.  In the 1 px slivers the
        client's stagger=43 leaves ambiguous (see the module docstring) the
        nearest centre wins, so the mapping is total and single-valued.
        """
        best: tuple[float, int] | None = None
        for tid in self.candidates(wx, wy):
            if exists is not None and not exists(tid):
                continue
            if not self.contains(tid, wx, wy):
                continue
            cx, cy = self.centre(tid)
            d = (wx - cx) ** 2 + (wy - cy) ** 2
            if best is None or d < best[0]:
                best = (d, tid)
        return best[1] if best else None


@dataclass(frozen=True)
class ViewTransform:
    """world <-> canvas, shared by the base map and every overlay."""
    cx: float            # world point at the canvas centre
    cy: float
    scale: float
    width: int           # canvas size in pixels
    height: int

    def to_screen(self, wx: float, wy: float) -> tuple[float, float]:
        return ((wx - self.cx) * self.scale + self.width / 2.0,
                (wy - self.cy) * self.scale + self.height / 2.0)

    def to_world(self, sx: float, sy: float) -> tuple[float, float]:
        return ((sx - self.width / 2.0) / self.scale + self.cx,
                (sy - self.height / 2.0) / self.scale + self.cy)

    def poly_to_screen(self, poly) -> list[float]:
        out: list[float] = []
        for wx, wy in poly:
            sx, sy = self.to_screen(wx, wy)
            out.extend((sx, sy))
        return out

    def visible_world_rect(self, pad: float = 0.0):
        x0, y0 = self.to_world(-pad, -pad)
        x1, y1 = self.to_world(self.width + pad, self.height + pad)
        return x0, y0, x1, y1


def lattice_from_registration(reg: dict) -> HexLattice:
    return HexLattice(x0=reg["x0"], y0=reg["y0"], dx=reg["dx"],
                      dy=reg["dy"], stagger=reg["stagger"])
