"""Endless seeded traffic, port of ``src/core/traffic.js``.

Rows of slow "dummy" cars are spawned ahead of the leading car and dropped
once every car is well past them. Each row blocks between 1 and
``max_blocked`` lanes and always leaves one free, so every row can be
passed. The same seed always gives the same road, in Python and in JS,
because every random draw happens in the same order.

The distance to the next row is measured from where the last spawned row
actually is now (traffic moves), not from a fixed coordinate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .car import Car, ControlType
from .rng import Rng, random_int, shuffled
from .road import Road


class TrafficGenerator:
    def __init__(
        self,
        road: Road,
        rng: Rng,
        *,
        first_row_y: float = -100,
        min_gap: int = 180,
        max_gap: int = 280,
        max_blocked: int | None = None,
        speed: float = 2,
        car_width: float = 30,
        car_height: float = 50,
        spawn_ahead: float = 1000,
        despawn_behind: float = 600,
        ramp_distance: float = 0,
    ) -> None:
        if max_blocked is None:
            max_blocked = road.lane_count - 1
        if not 1 <= max_blocked <= road.lane_count - 1:
            raise ValueError("max_blocked must leave at least one free lane")
        if ramp_distance < 0:
            raise ValueError("ramp_distance must be 0 or more")
        if min_gap < car_height or max_gap < min_gap:
            raise ValueError(
                "row gaps must be at least one car long and min_gap <= max_gap"
            )
        self.road = road
        self.rng = rng
        self.first_row_y = first_row_y
        self.min_gap = min_gap
        self.max_gap = max_gap
        self.max_blocked = max_blocked
        self.speed = speed
        self.car_width = car_width
        self.car_height = car_height
        self.spawn_ahead = spawn_ahead
        self.despawn_behind = despawn_behind
        self.ramp_distance = ramp_distance

        self.cars: list[Car] = []
        self.rows = 0
        self._last_row_car: Car | None = None
        self._next_gap = 0

    # -- lane picking -------------------------------------------------------

    @staticmethod
    def blocked_count(max_blocked: int, difficulty: float, rng: Rng) -> int:
        """1 lane, plus one per extra lane that wins a difficulty-weighted coin."""
        count = 1
        for _ in range(2, max_blocked + 1):
            if rng() < difficulty:
                count += 1
        return count

    @classmethod
    def pick_blocked_lanes(
        cls,
        lane_count: int,
        max_blocked: int,
        rng: Rng,
        difficulty: float | None = None,
    ) -> list[int]:
        if difficulty is None:
            count = random_int(rng, 1, max_blocked)
        else:
            count = cls.blocked_count(max_blocked, difficulty, rng)
        return sorted(shuffled(rng, range(lane_count))[:count])

    def difficulty_at(self, y: float) -> float | None:
        """0 to 1 along the ramp, or None when the ramp is off."""
        if not self.ramp_distance:
            return None
        along = (self.first_row_y - y) / self.ramp_distance
        return max(0.0, min(1.0, along))

    @staticmethod
    def seed_for(base_seed: object, generation: int, rotate: bool) -> str:
        """Seed of a generation's road: ``"<base>#N"`` when rotating."""
        base = str(base_seed).strip() or "1"
        return f"{base}#{generation}" if rotate else base

    # -- spawning -----------------------------------------------------------

    def next_row_y(self) -> float:
        if self._last_row_car is None:
            return self.first_row_y
        return self._last_row_car.y - self._next_gap

    def _spawn_row(self, y: float) -> None:
        difficulty = self.difficulty_at(y)
        lanes = self.pick_blocked_lanes(
            self.road.lane_count, self.max_blocked, self.rng, difficulty
        )
        row_car = None
        for lane in lanes:
            car = Car(
                self.road.lane_center(lane),
                y,
                self.car_width,
                self.car_height,
                ControlType.DUMMY,
                max_speed=self.speed,
                speed=self.speed,
                lane=lane,
                row=self.rows,
            )
            self.cars.append(car)
            row_car = car
        self.rows += 1
        self._last_row_car = row_car
        # Harder rows come closer together: the top of the gap range shrinks
        # towards min_gap. JS Math.round rounds .5 up, Python's round() does
        # not, hence floor(x + 0.5).
        if difficulty is None:
            max_gap = self.max_gap
        else:
            raw = self.max_gap - (self.max_gap - self.min_gap) * difficulty
            max_gap = math.floor(raw + 0.5)
        self._next_gap = random_int(self.rng, self.min_gap, max_gap)

    def update(self, leader_y: float, rear_y: float | None = None) -> list[Car]:
        """Top up rows ahead of the leader and drop rows nobody can reach.

        Call once per frame, before the traffic cars move. ``rear_y`` is the
        y of the hindmost car still driving.
        """
        if rear_y is None:
            rear_y = leader_y
        while self.next_row_y() > leader_y - self.spawn_ahead:
            self._spawn_row(self.next_row_y())
        limit = max(leader_y, rear_y) + self.despawn_behind
        self.cars = [c for c in self.cars if c.y <= limit]
        return self.cars


def step_traffic(cars: Sequence[Car], road: Road) -> None:
    """Move every traffic car one frame. They only check the road borders."""
    for car in cars:
        car.update(road.borders, ())
