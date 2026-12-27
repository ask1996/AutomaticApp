"""How fast to drive at each point of a path.

Three limits, in order:

1. Curvature: lateral acceleration is v^2 * curvature, so on a bend of
   curvature k the speed is capped at sqrt(a_lat_max / |k|).
2. Acceleration: a forward pass makes sure the car can actually speed up
   from one point to the next (v^2 <= v_prev^2 + 2 a ds).
3. Braking: a backward pass makes sure it can slow down in time for the
   next bend or the stop at the end.

This is the standard "forward-backward" profile. It treats each limit on
its own; a friction circle (sharing grip between braking and turning)
would be the next refinement.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def speed_profile(
    s: Sequence[float],
    curvature: Sequence[float],
    *,
    max_speed: float,
    max_lateral_accel: float = 2.0,
    max_accel: float = 1.5,
    max_decel: float = 3.0,
    start_speed: float = 0.0,
    end_speed: float = 0.0,
) -> list[float]:
    if len(s) != len(curvature) or len(s) < 2:
        raise ValueError("need matching s and curvature lists, at least 2 points")
    if min(max_speed, max_lateral_accel, max_accel, max_decel) <= 0:
        raise ValueError("limits must be positive")
    v = [
        min(max_speed, math.sqrt(max_lateral_accel / abs(k)) if k else max_speed)
        for k in curvature
    ]
    v[0] = min(v[0], start_speed)
    v[-1] = min(v[-1], end_speed)
    for i in range(1, len(v)):
        ds = s[i] - s[i - 1]
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * max_accel * ds))
    for i in range(len(v) - 2, -1, -1):
        ds = s[i + 1] - s[i]
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * max_decel * ds))
    return v


def travel_time(s: Sequence[float], v: Sequence[float]) -> float:
    """Time to drive the profile, assuming constant acceleration between points."""
    total = 0.0
    for i in range(1, len(s)):
        avg = (v[i] + v[i - 1]) / 2
        if avg <= 0:
            return math.inf
        total += (s[i] - s[i - 1]) / avg
    return total
