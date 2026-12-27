"""Extended Kalman filter for a car: wheel odometry plus GPS.

State ``[x, y, yaw, v]``. The prediction step uses what the car measures
about itself, acceleration and yaw rate (an IMU, or wheel speeds), in a
unicycle model; GPS fixes then correct the drift that dead reckoning
always builds up.

The motion model is nonlinear (cos and sin of the heading), so the
covariance is propagated with its Jacobian, linearised at the current
estimate. That is the "extended" part, and also its weakness: with a very
wrong heading the linearisation is poor. An unscented filter handles that
better.

GPS sometimes jumps by tens of metres (multipath near buildings). Each fix
is checked against the prediction first; one whose NIS is beyond the 99.9%
chi-square bound is ignored rather than allowed to drag the estimate away.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..control.path import wrap_angle
from .linalg import (
    Matrix,
    Vector,
    add,
    diag,
    identity,
    inverse,
    matmul,
    matvec,
    sub,
    symmetrize,
    transpose,
)

CHI2_2DOF_999 = 13.816  # 99.9% point of chi-square with 2 degrees of freedom


@dataclass
class GpsImuEKF:
    x: Vector = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    P: Matrix = field(default_factory=lambda: diag([10, 10, 1, 4]))
    accel_std: float = 0.5  # m/s^2, noise on the measured acceleration
    yaw_rate_std: float = 0.02  # rad/s, noise on the gyro
    gps_std: float = 2.0  # m
    gate: float | None = CHI2_2DOF_999
    rejected: int = 0

    def predict(self, dt: float, accel: float, yaw_rate: float) -> Vector:
        if dt <= 0:
            raise ValueError("dt must be positive")
        px, py, yaw, v = self.x
        c, s = math.cos(yaw), math.sin(yaw)
        self.x = [
            px + v * c * dt,
            py + v * s * dt,
            wrap_angle(yaw + yaw_rate * dt),
            max(0.0, v + accel * dt),
        ]
        # Jacobian of the motion model with respect to the state.
        jac_f = [
            [1, 0, -v * s * dt, c * dt],
            [0, 1, v * c * dt, s * dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
        # The noise enters through the two inputs; map it into the state.
        jac_u = [[0, 0], [0, 0], [0, dt], [dt, 0]]
        q_u = diag([self.accel_std**2, self.yaw_rate_std**2])
        q = matmul(matmul(jac_u, q_u), transpose(jac_u))
        self.P = symmetrize(add(matmul(matmul(jac_f, self.P), transpose(jac_f)), q))
        return self.x

    def update_gps(self, z: Sequence[float]) -> float | None:
        """Fuse a GPS fix (x, y). Returns its NIS, or None if it was gated out."""
        h = [[1, 0, 0, 0], [0, 1, 0, 0]]
        r = diag([self.gps_std**2, self.gps_std**2])
        y = [z[0] - self.x[0], z[1] - self.x[1]]
        s = add(matmul(matmul(h, self.P), transpose(h)), r)
        s_inv = inverse(s)
        nis = sum(a * b for a, b in zip(y, matvec(s_inv, y), strict=True))
        if self.gate is not None and nis > self.gate:
            self.rejected += 1
            return None
        k = matmul(matmul(self.P, transpose(h)), s_inv)
        dx = matvec(k, y)
        self.x = [xi + d for xi, d in zip(self.x, dx, strict=True)]
        self.x[2] = wrap_angle(self.x[2])
        i_kh = sub(identity(4), matmul(k, h))
        self.P = symmetrize(
            add(
                matmul(matmul(i_kh, self.P), transpose(i_kh)),
                matmul(matmul(k, r), transpose(k)),
            )
        )
        return nis
