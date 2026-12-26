"""Kinematic bicycle model, referenced at the rear axle.

The car is collapsed to two wheels on its centre line: a steered front
wheel and a fixed rear wheel, ``wheelbase`` apart. Assuming the wheels do
not slip, the rear axle moves along the car's heading and the heading turns
at ``v * tan(steer) / wheelbase``.

That no-slip assumption holds well at low lateral acceleration (city
speeds, gentle curves) and breaks down when tyres saturate. For that
regime a dynamic bicycle model with a tyre model is needed.

The state is integrated with RK4, a few substeps per call, so a coarse
control period (say 0.1 s) does not cut corners the way plain Euler does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .path import wrap_angle


@dataclass(frozen=True)
class VehicleParams:
    wheelbase: float = 2.7  # m, a mid-size car
    max_steer: float = math.radians(35)
    max_steer_rate: float = math.radians(60)  # rad/s, how fast the wheel turns
    max_accel: float = 3.0  # m/s^2
    max_decel: float = 6.0  # m/s^2, braking
    max_speed: float = 30.0  # m/s
    width: float = 1.8

    def __post_init__(self) -> None:
        if self.wheelbase <= 0:
            raise ValueError("wheelbase must be positive")
        if not 0 < self.max_steer < math.pi / 2:
            raise ValueError("max_steer must be between 0 and 90 degrees")


@dataclass(frozen=True)
class VehicleState:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0
    steer: float = 0.0  # current front wheel angle

    def front_axle(self, wheelbase: float) -> tuple[float, float]:
        return (
            self.x + wheelbase * math.cos(self.yaw),
            self.y + wheelbase * math.sin(self.yaw),
        )


class KinematicBicycle:
    def __init__(
        self,
        params: VehicleParams | None = None,
        state: VehicleState | None = None,
        substeps: int = 4,
    ) -> None:
        self.params = params or VehicleParams()
        self.state = state or VehicleState()
        if substeps < 1:
            raise ValueError("substeps must be at least 1")
        self.substeps = substeps

    def step(self, dt: float, accel: float, steer: float) -> VehicleState:
        """Advance by ``dt`` seconds with the commanded acceleration and steer.

        Commands are clamped to what the car can do: steering angle and
        steering rate limits, acceleration and braking limits. Speed never
        goes negative (no reversing in this model).
        """
        if dt <= 0:
            raise ValueError("dt must be positive")
        p = self.params
        s = self.state
        accel = min(max(accel, -p.max_decel), p.max_accel)
        steer = min(max(steer, -p.max_steer), p.max_steer)
        # The wheel cannot jump to a new angle; it turns at a limited rate.
        max_change = p.max_steer_rate * dt
        steer = s.steer + min(max(steer - s.steer, -max_change), max_change)

        h = dt / self.substeps
        x, y, yaw, v = s.x, s.y, s.yaw, s.v
        for _ in range(self.substeps):
            x, y, yaw, v = self._rk4(x, y, yaw, v, accel, steer, h)
            v = min(max(v, 0.0), p.max_speed)
        self.state = replace(s, x=x, y=y, yaw=wrap_angle(yaw), v=v, steer=steer)
        return self.state

    def _deriv(
        self, yaw: float, v: float, accel: float, steer: float
    ) -> tuple[float, float, float, float]:
        if v <= 0 and accel < 0:
            accel = 0.0  # a stopped car does not brake into reverse
        return (
            v * math.cos(yaw),
            v * math.sin(yaw),
            v * math.tan(steer) / self.params.wheelbase,
            accel,
        )

    def _rk4(
        self,
        x: float,
        y: float,
        yaw: float,
        v: float,
        accel: float,
        steer: float,
        h: float,
    ) -> tuple[float, float, float, float]:
        k1 = self._deriv(yaw, v, accel, steer)
        k2 = self._deriv(yaw + h / 2 * k1[2], v + h / 2 * k1[3], accel, steer)
        k3 = self._deriv(yaw + h / 2 * k2[2], v + h / 2 * k2[3], accel, steer)
        k4 = self._deriv(yaw + h * k3[2], v + h * k3[3], accel, steer)

        def comb(i: int) -> float:
            return (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) * h / 6

        return x + comb(0), y + comb(1), yaw + comb(2), v + comb(3)

    @staticmethod
    def turning_radius(params: VehicleParams, steer: float) -> float:
        """Radius of the circle the rear axle drives at a fixed steer angle."""
        if steer == 0:
            return math.inf
        return params.wheelbase / math.tan(abs(steer))
