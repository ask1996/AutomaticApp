"""Axis-aligned bounding boxes, the cheap check before exact polygon tests."""

from __future__ import annotations

from collections.abc import Iterable
from typing import NamedTuple

from ..geometry import Point


class Bounds(NamedTuple):
    min_x: float
    max_x: float
    min_y: float
    max_y: float

    @classmethod
    def of(cls, points: Iterable[Point]) -> Bounds:
        xs, ys = zip(*((p.x, p.y) for p in points), strict=True)
        return cls(min(xs), max(xs), min(ys), max(ys))

    def overlaps(self, other: Bounds) -> bool:
        """True when the boxes touch or overlap."""
        return (
            self.min_x <= other.max_x
            and self.max_x >= other.min_x
            and self.min_y <= other.max_y
            and self.max_y >= other.min_y
        )

    def grow(self, margin: float) -> Bounds:
        return Bounds(
            self.min_x - margin,
            self.max_x + margin,
            self.min_y - margin,
            self.max_y + margin,
        )
