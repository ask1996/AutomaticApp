"""PID controller with the fixes a textbook PID needs in practice.

- Derivative on the measurement, not the error, so a step in the setpoint
  does not cause a spike ("derivative kick").
- A low-pass filter on the derivative, because differentiating a noisy
  signal amplifies the noise.
- Anti-windup by conditional integration: while the output is saturated
  and the error would push it further, the integral stops growing. Without
  it the integral keeps charging while the car is at full throttle, and
  the speed overshoots badly once the limit is released.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class PID:
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    out_min: float = -math.inf
    out_max: float = math.inf
    derivative_tau: float = 0.0  # s, filter time constant; 0 = no filter

    _integral: float = field(default=0.0, init=False)
    _prev_measurement: float | None = field(default=None, init=False)
    _d_filtered: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if self.out_min >= self.out_max:
            raise ValueError("out_min must be below out_max")

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_measurement = None
        self._d_filtered = 0.0

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        if dt <= 0:
            raise ValueError("dt must be positive")
        error = setpoint - measurement

        if self._prev_measurement is None:
            d_raw = 0.0
        else:
            d_raw = -(measurement - self._prev_measurement) / dt
        self._prev_measurement = measurement
        if self.derivative_tau > 0:
            alpha = dt / (self.derivative_tau + dt)
            self._d_filtered += alpha * (d_raw - self._d_filtered)
        else:
            self._d_filtered = d_raw

        candidate = self._integral + error * dt
        unclamped = self.kp * error + self.ki * candidate + self.kd * self._d_filtered
        saturated_high = unclamped > self.out_max and error > 0
        saturated_low = unclamped < self.out_min and error < 0
        if not (saturated_high or saturated_low):
            self._integral = candidate

        out = self.kp * error + self.ki * self._integral + self.kd * self._d_filtered
        return min(max(out, self.out_min), self.out_max)
