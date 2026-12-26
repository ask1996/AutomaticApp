"""A reference path for controllers to follow: a polyline with arc length.

Controllers keep asking the same three questions: where on the path am I,
how far off it am I, and which way does it point here. :class:`Path`
answers them with a projection onto the nearest segment.

Projection searches every segment, which is O(n) per call. That is fine
for the few hundred points a planner produces; for long maps a KD-tree or
a windowed search around the last match would be the next step.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass

from ..geometry import Point


@dataclass(frozen=True)
class Projection:
    s: float  # arc length of the closest point
    point: Point
    cross_track: float  # signed distance, positive = query point left of path
    heading: float  # heading of the path at the closest point
    segment: int


class Path:
    def __init__(self, points: Sequence[tuple[float, float]]) -> None:
        pts = [Point(float(x), float(y)) for x, y in points]
        # Repeated points make zero-length segments with no heading.
        cleaned = [pts[0]] if pts else []
        for p in pts[1:]:
            if math.dist(p, cleaned[-1]) > 1e-9:
                cleaned.append(p)
        if len(cleaned) < 2:
            raise ValueError("a path needs at least two distinct points")
        self.points = cleaned
        self.s = [0.0]
        for a, b in zip(cleaned, cleaned[1:], strict=False):
            self.s.append(self.s[-1] + math.dist(a, b))

    @property
    def length(self) -> float:
        return self.s[-1]

    def __len__(self) -> int:
        return len(self.points)

    def segment_heading(self, i: int) -> float:
        a, b = self.points[i], self.points[i + 1]
        return math.atan2(b.y - a.y, b.x - a.x)

    def point_at(self, s: float) -> Point:
        """Point at arc length ``s``, clamped to the path's ends."""
        s = min(max(s, 0.0), self.length)
        i = min(bisect.bisect_right(self.s, s) - 1, len(self.points) - 2)
        a, b = self.points[i], self.points[i + 1]
        t = (s - self.s[i]) / (self.s[i + 1] - self.s[i])
        return Point(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)

    def heading_at(self, s: float) -> float:
        s = min(max(s, 0.0), self.length)
        i = min(bisect.bisect_right(self.s, s) - 1, len(self.points) - 2)
        return self.segment_heading(i)

    def project(self, x: float, y: float) -> Projection:
        best: Projection | None = None
        best_d2 = math.inf
        for i in range(len(self.points) - 1):
            a, b = self.points[i], self.points[i + 1]
            dx, dy = b.x - a.x, b.y - a.y
            seg2 = dx * dx + dy * dy
            t = ((x - a.x) * dx + (y - a.y) * dy) / seg2
            t = min(max(t, 0.0), 1.0)
            px, py = a.x + dx * t, a.y + dy * t
            d2 = (x - px) ** 2 + (y - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                # Cross product sign: is the query point left or right of AB?
                side = dx * (y - a.y) - dy * (x - a.x)
                dist = math.sqrt(d2)
                best = Projection(
                    s=self.s[i] + t * math.sqrt(seg2),
                    point=Point(px, py),
                    cross_track=dist if side > 0 else -dist,
                    heading=math.atan2(dy, dx),
                    segment=i,
                )
        assert best is not None
        return best

    def curvature(self) -> list[float]:
        """Signed curvature (1/radius) at every point, from its two neighbours.

        Uses the circle through three consecutive points (Menger curvature).
        End points copy their neighbour. Positive = turning left.
        """
        n = len(self.points)
        if n < 3:
            return [0.0] * n
        k = [0.0] * n
        for i in range(1, n - 1):
            a, b, c = self.points[i - 1], self.points[i], self.points[i + 1]
            cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
            denom = math.dist(a, b) * math.dist(b, c) * math.dist(a, c)
            k[i] = 0.0 if denom == 0 else 2 * cross / denom
        k[0], k[-1] = k[1], k[-2]
        return k


def wrap_angle(a: float) -> float:
    """Angle in (-pi, pi]."""
    a = math.fmod(a + math.pi, 2 * math.pi)
    if a <= 0:
        a += 2 * math.pi
    return a - math.pi
