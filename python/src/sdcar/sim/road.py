"""A straight road with lanes, port of ``src/core/road.js``.

The road runs along the y axis and is "infinite": its borders reach a
million pixels in both directions, which is further than any car gets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..geometry import Point
from ..sensor import Segment

_INFINITY = 1_000_000.0


@dataclass
class Road:
    x: float
    width: float
    lane_count: int = 3
    borders: list[Segment] = field(init=False)

    def __post_init__(self) -> None:
        if self.lane_count < 1:
            raise ValueError("a road needs at least one lane")
        if self.width <= 0:
            raise ValueError("road width must be positive")
        self.borders = [
            (Point(self.left, -_INFINITY), Point(self.left, _INFINITY)),
            (Point(self.right, -_INFINITY), Point(self.right, _INFINITY)),
        ]

    @classmethod
    def default(cls) -> Road:
        """The road the browser draws on its 200px wide canvas."""
        return cls(x=100, width=180, lane_count=3)

    @property
    def left(self) -> float:
        return self.x - self.width / 2

    @property
    def right(self) -> float:
        return self.x + self.width / 2

    @property
    def lane_width(self) -> float:
        return self.width / self.lane_count

    def lane_center(self, lane: int) -> float:
        """x of a lane's centre. Out-of-range lanes are clamped, as in JS."""
        lane = max(0, min(lane, self.lane_count - 1))
        return self.left + self.lane_width / 2 + lane * self.lane_width
