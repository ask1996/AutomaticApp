"""Occupancy grid: the world as a chessboard of free and blocked cells.

Cells are addressed ``(row, col)``; ``resolution`` is the cell size in
metres and cell (0, 0) has its centre at ``origin + resolution / 2``. World
x grows with the column, world y with the row.

:meth:`OccupancyGrid.inflate` grows every obstacle by the car's radius, so
a planner can treat the car as a point: any free cell in the inflated grid
is a place the car's centre can be without touching anything.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

Cell = tuple[int, int]


@dataclass
class OccupancyGrid:
    blocked: list[list[bool]]
    resolution: float = 1.0
    origin: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if not self.blocked or not self.blocked[0]:
            raise ValueError("grid must have at least one cell")
        width = len(self.blocked[0])
        if any(len(row) != width for row in self.blocked):
            raise ValueError("every grid row must be the same length")
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")

    @classmethod
    def empty(cls, rows: int, cols: int, resolution: float = 1.0) -> OccupancyGrid:
        return cls([[False] * cols for _ in range(rows)], resolution)

    @classmethod
    def from_strings(
        cls, lines: Sequence[str], resolution: float = 1.0
    ) -> OccupancyGrid:
        """Build from text art: ``#`` is blocked, anything else is free.

        The first line is the top of the map (highest row), so the picture
        reads the right way up.
        """
        return cls([[ch == "#" for ch in line] for line in reversed(lines)], resolution)

    @property
    def rows(self) -> int:
        return len(self.blocked)

    @property
    def cols(self) -> int:
        return len(self.blocked[0])

    def in_bounds(self, cell: Cell) -> bool:
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_free(self, cell: Cell) -> bool:
        return self.in_bounds(cell) and not self.blocked[cell[0]][cell[1]]

    def set_blocked(self, cells: Iterable[Cell], value: bool = True) -> None:
        for r, c in cells:
            if self.in_bounds((r, c)):
                self.blocked[r][c] = value

    def add_rect(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """Block every cell whose centre lies in the world rectangle."""
        r0, c0 = self.to_cell(min(x0, x1), min(y0, y1))
        r1, c1 = self.to_cell(max(x0, x1), max(y0, y1))
        self.set_blocked((r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1))

    def to_cell(self, x: float, y: float) -> Cell:
        ox, oy = self.origin
        return (
            math.floor((y - oy) / self.resolution),
            math.floor((x - ox) / self.resolution),
        )

    def to_world(self, cell: Cell) -> tuple[float, float]:
        ox, oy = self.origin
        r, c = cell
        return (ox + (c + 0.5) * self.resolution, oy + (r + 0.5) * self.resolution)

    def neighbours(self, cell: Cell) -> Iterator[tuple[Cell, float]]:
        """8-connected moves with their cost in cells (1 or sqrt 2).

        A diagonal move is only allowed when both cells it squeezes between
        are free, so paths never cut the corner of an obstacle.
        """
        r, c = cell
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == dc == 0:
                    continue
                nxt = (r + dr, c + dc)
                if not self.is_free(nxt):
                    continue
                if (
                    dr
                    and dc
                    and not (self.is_free((r + dr, c)) and self.is_free((r, c + dc)))
                ):
                    continue
                yield nxt, math.sqrt(2) if dr and dc else 1.0

    def inflate(self, radius: float) -> OccupancyGrid:
        """A copy with every obstacle grown by ``radius`` metres."""
        reach = math.ceil(radius / self.resolution)
        offsets = [
            (dr, dc)
            for dr in range(-reach, reach + 1)
            for dc in range(-reach, reach + 1)
            if math.hypot(dr, dc) * self.resolution <= radius
        ]
        out = [row[:] for row in self.blocked]
        for r in range(self.rows):
            for c in range(self.cols):
                if self.blocked[r][c]:
                    for dr, dc in offsets:
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < self.rows and 0 <= cc < self.cols:
                            out[rr][cc] = True
        return OccupancyGrid(out, self.resolution, self.origin)

    def segment_is_free(self, a: tuple[float, float], b: tuple[float, float]) -> bool:
        """True if the straight world segment a-b crosses only free cells.

        Samples the segment every quarter cell, which is conservative enough
        for an inflated grid.
        """
        steps = max(1, math.ceil(math.dist(a, b) / (self.resolution / 4)))
        for i in range(steps + 1):
            t = i / steps
            x = a[0] + (b[0] - a[0]) * t
            y = a[1] + (b[1] - a[1]) * t
            if not self.is_free(self.to_cell(x, y)):
                return False
        return True
