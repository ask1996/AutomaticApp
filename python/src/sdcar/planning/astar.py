"""A* search on an occupancy grid.

A* expands cells in order of ``cost so far + heuristic``. With an
admissible heuristic (one that never overestimates the remaining cost) the
first time the goal comes off the queue its path is the cheapest one.

On an 8-connected grid the exact cost of an obstacle-free trip is the
*octile* distance, so that is the heuristic: as tight as possible while
staying admissible, which keeps the search small. ``weight > 1`` gives
weighted A*: faster, but the path can then be up to ``weight`` times
longer than the best. ``weight = 0`` turns it into Dijkstra.
"""

from __future__ import annotations

import heapq
import itertools
import logging
import math
from dataclasses import dataclass

from .grid import Cell, OccupancyGrid

log = logging.getLogger(__name__)

_SQRT2 = math.sqrt(2)


@dataclass(frozen=True)
class SearchResult:
    cells: list[Cell]  # start to goal, empty if there is no path
    cost: float  # in metres
    expanded: int  # cells taken off the queue, a measure of the work done

    @property
    def found(self) -> bool:
        return bool(self.cells)


def octile(a: Cell, b: Cell) -> float:
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return (dr + dc) + (_SQRT2 - 2) * min(dr, dc)


def astar(
    grid: OccupancyGrid, start: Cell, goal: Cell, weight: float = 1.0
) -> SearchResult:
    if weight < 0:
        raise ValueError("weight must be 0 or more")
    for name, cell in (("start", start), ("goal", goal)):
        if not grid.is_free(cell):
            raise ValueError(f"{name} {cell} is blocked or off the grid")

    counter = itertools.count()  # tie-breaker so the heap never compares cells
    g: dict[Cell, float] = {start: 0.0}
    parent: dict[Cell, Cell] = {}
    queue = [(weight * octile(start, goal), 0.0, next(counter), start)]
    closed: set[Cell] = set()

    while queue:
        _, cost, _, cell = heapq.heappop(queue)
        if cell in closed:
            continue  # a stale entry; a cheaper one was already expanded
        closed.add(cell)
        if cell == goal:
            path = [cell]
            while path[-1] in parent:
                path.append(parent[path[-1]])
            path.reverse()
            log.debug("A* found %d cells, expanded %d", len(path), len(closed))
            return SearchResult(path, cost * grid.resolution, len(closed))
        for nxt, step in grid.neighbours(cell):
            new_cost = cost + step
            if new_cost < g.get(nxt, math.inf):
                g[nxt] = new_cost
                parent[nxt] = cell
                f = new_cost + weight * octile(nxt, goal)
                heapq.heappush(queue, (f, new_cost, next(counter), nxt))

    log.debug("A* found no path, expanded %d", len(closed))
    return SearchResult([], math.inf, len(closed))
