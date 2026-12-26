"""Pure pursuit steering: aim the car at a point a little way down the path.

Pick a goal point on the path ``lookahead`` metres ahead of the rear axle,
then steer onto the circular arc that passes through it. For a bicycle
model that arc needs steer = atan(2 * L * sin(alpha) / lookahead), with
``alpha`` the angle between the car's heading and the goal point.

The lookahead grows with speed (``k * v + min_lookahead``): short looks
track tightly but weave at speed, long looks are smooth but cut corners.
Pure pursuit always cuts corners a little, because the goal point is
already round the bend. Stanley (``stanley.py``) does not, at the cost of
being more sensitive to noise in the heading.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..geometry import Point
from .bicycle import VehicleState
from .path import Path


@dataclass
class PurePursuit:
    path: Path
    wheelbase: float = 2.7
    k: float = 0.6  # s, lookahead per m/s of speed
    min_lookahead: float = 3.0  # m
    _last_s: float = 0.0

    def lookahead(self, v: float) -> float:
        return self.k * v + self.min_lookahead

    def goal_point(self, state: VehicleState) -> Point:
        proj = self.path.project(state.x, state.y)
        # Never pick a goal behind one picked earlier: on a path that comes
        # back near itself, the nearest point can jump to the wrong lap.
        s = max(proj.s, self._last_s)
        self._last_s = s
        return self.path.point_at(s + self.lookahead(state.v))

    def steer(self, state: VehicleState) -> float:
        goal = self.goal_point(state)
        alpha = math.atan2(goal.y - state.y, goal.x - state.x) - state.yaw
        ld = max(math.hypot(goal.x - state.x, goal.y - state.y), 1e-6)
        return math.atan2(2 * self.wheelbase * math.sin(alpha), ld)

    def finished(self, state: VehicleState, tolerance: float = 1.0) -> bool:
        end = self.path.points[-1]
        return math.hypot(end.x - state.x, end.y - state.y) < tolerance
