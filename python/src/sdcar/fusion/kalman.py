"""Linear Kalman filter, plus a constant-velocity model for tracking.

Each step has two halves:

- predict: push the estimate forward with the motion model; uncertainty
  grows by the process noise ``Q``.
- update: blend in a measurement. The Kalman gain decides how much to trust
  it, from the predicted uncertainty ``P`` versus the sensor noise ``R``.

``update`` returns the normalised innovation squared (NIS). For a filter
whose noise settings match reality, NIS follows a chi-square distribution
with as many degrees of freedom as the measurement has values, so its
average is a cheap health check: much higher means the filter is
overconfident (Q or R too small), much lower means it is too timid.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .linalg import (
    Matrix,
    Vector,
    add,
    identity,
    inverse,
    matmul,
    matvec,
    sub,
    symmetrize,
    transpose,
)


@dataclass
class KalmanFilter:
    x: Vector  # state estimate
    P: Matrix  # state covariance
    F: Matrix  # motion model
    Q: Matrix  # process noise
    H: Matrix  # measurement model
    R: Matrix  # measurement noise

    def predict(self) -> Vector:
        self.x = matvec(self.F, self.x)
        self.P = symmetrize(
            add(matmul(matmul(self.F, self.P), transpose(self.F)), self.Q)
        )
        return self.x

    def innovation(self, z: Sequence[float]) -> tuple[Vector, Matrix]:
        y = [zi - hi for zi, hi in zip(z, matvec(self.H, self.x), strict=True)]
        s = add(matmul(matmul(self.H, self.P), transpose(self.H)), self.R)
        return y, s

    def update(self, z: Sequence[float]) -> float:
        y, s = self.innovation(z)
        s_inv = inverse(s)
        k = matmul(matmul(self.P, transpose(self.H)), s_inv)
        self.x = [xi + dx for xi, dx in zip(self.x, matvec(k, y), strict=True)]
        # Joseph form: (I-KH) P (I-KH)^T + K R K^T. Longer than (I-KH) P,
        # but it stays positive definite even with rounding errors.
        i_kh = sub(identity(len(self.x)), matmul(k, self.H))
        self.P = symmetrize(
            add(
                matmul(matmul(i_kh, self.P), transpose(i_kh)),
                matmul(matmul(k, self.R), transpose(k)),
            )
        )
        return sum(a * b for a, b in zip(y, matvec(s_inv, y), strict=True))


def constant_velocity(
    dt: float,
    accel_std: float,
    meas_std: float,
    x0: Sequence[float] = (0, 0, 0, 0),
    p0: float = 10.0,
) -> KalmanFilter:
    """Track [x, y, vx, vy] from position measurements.

    The unknown acceleration is treated as white noise with standard
    deviation ``accel_std`` (the "discrete white noise acceleration" model),
    which gives the Q below.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")
    q = accel_std**2
    dt2, dt3, dt4 = dt**2, dt**3, dt**4
    return KalmanFilter(
        x=[float(v) for v in x0],
        P=[[p0 if i == j else 0.0 for j in range(4)] for i in range(4)],
        F=[[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]],
        Q=[
            [q * dt4 / 4, 0, q * dt3 / 2, 0],
            [0, q * dt4 / 4, 0, q * dt3 / 2],
            [q * dt3 / 2, 0, q * dt2, 0],
            [0, q * dt3 / 2, 0, q * dt2],
        ],
        H=[[1, 0, 0, 0], [0, 1, 0, 0]],
        R=[[meas_std**2, 0], [0, meas_std**2]],
    )
