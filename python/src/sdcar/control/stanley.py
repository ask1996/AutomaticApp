"""Stanley steering, from Stanford's DARPA Grand Challenge car.

Steer to line the car up with the path (heading error), plus a term that
pulls the front axle back onto it (cross-track error):

    steer = heading_error + atan(k * e / (v + softening))

The ``softening`` constant keeps the correction from blowing up at walking
pace. Measured at the front axle, which is what makes the error converge
exponentially in the kinematic model. Good at tracking exactly, including
on corners; jittery if the heading estimate is noisy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .bicycle import VehicleState
from .path import Path, wrap_angle


@dataclass
class Stanley:
    path: Path
    wheelbase: float = 2.7
    k: float = 1.5
    softening: float = 1.0  # m/s

    def steer(self, state: VehicleState) -> float:
        fx, fy = state.front_axle(self.wheelbase)
        proj = self.path.project(fx, fy)
        heading_error = wrap_angle(proj.heading - state.yaw)
        # cross_track > 0 means we are left of the path, so steer right.
        correction = math.atan2(-self.k * proj.cross_track, state.v + self.softening)
        return heading_error + correction
