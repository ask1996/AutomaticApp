"""Turn a staircase of grid cells into a path a car can drive.

Two steps:

1. :func:`shortcut` drops every waypoint it can skip with a straight,
   collision-free line. Grid paths zig-zag in 45 degree steps; this leaves
   only the corners that matter.
2. :func:`smooth` rounds those corners. It resamples the path densely,
   then repeatedly pulls each point towards its neighbours (smoothness)
   while a weaker pull keeps it near where it started (fidelity). A
   step that would move a point into an obstacle is skipped. This is the
   gradient-descent smoother from Thrun's AI for Robotics course.

Plan on a grid inflated a little more than the one passed to ``smooth``
(say car radius + 1 m against car radius). Otherwise the planned path hugs
the obstacles and the corner points, the ones that most need to move, are
pinned against them.

The result is smooth enough for pure pursuit but has no hard curvature
guarantee. A planner that needs one (parking, tight turns) should plan in
the car's own motion, as Hybrid A* or a lattice planner does.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .grid import OccupancyGrid

Waypoint = tuple[float, float]


def shortcut(grid: OccupancyGrid, points: Sequence[Waypoint]) -> list[Waypoint]:
    """Greedy line-of-sight pruning: from each kept point jump as far as possible."""
    if len(points) <= 2:
        return list(points)
    out = [points[0]]
    i = 0
    while i < len(points) - 1:
        j = len(points) - 1
        while j > i + 1 and not grid.segment_is_free(points[i], points[j]):
            j -= 1
        out.append(points[j])
        i = j
    return out


def resample(points: Sequence[Waypoint], spacing: float) -> list[Waypoint]:
    """Points every ``spacing`` metres along the polyline, ends kept."""
    if spacing <= 0:
        raise ValueError("spacing must be positive")
    out = [points[0]]
    for a, b in zip(points, points[1:], strict=False):
        length = math.dist(a, b)
        n = max(1, math.ceil(length / spacing))
        for k in range(1, n + 1):
            t = k / n
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


def smooth(
    points: Sequence[Waypoint],
    grid: OccupancyGrid | None = None,
    *,
    fidelity: float = 0.1,
    smoothness: float = 0.3,
    tolerance: float = 1e-6,
    max_iterations: int = 2000,
) -> list[Waypoint]:
    """Gradient-descent smoothing. The first and last point never move."""
    original = [tuple(p) for p in points]
    path = [list(p) for p in points]
    if len(path) < 3:
        return [tuple(p) for p in path]  # type: ignore[misc]
    for _ in range(max_iterations):
        change = 0.0
        for i in range(1, len(path) - 1):
            before = path[i][:]
            for d in (0, 1):
                path[i][d] += fidelity * (original[i][d] - path[i][d])
                path[i][d] += smoothness * (
                    path[i - 1][d] + path[i + 1][d] - 2 * path[i][d]
                )
            # A step into an obstacle is undone, so the point waits where it
            # was until its neighbours have moved enough to pull it clear.
            if grid is not None and not grid.is_free(grid.to_cell(*path[i])):
                path[i] = before
            change += abs(path[i][0] - before[0]) + abs(path[i][1] - before[1])
        if change < tolerance:
            break
    return [(p[0], p[1]) for p in path]
