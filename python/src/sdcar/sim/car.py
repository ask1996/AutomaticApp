"""Car physics, damage and progress tracking, port of ``src/core/car.js``.

The physics is deliberately simple (it is what the browser cars learned
on): speed goes up by ``acceleration`` per frame while forward is held,
friction pulls it back towards 0, and steering turns the heading by a fixed
rate per frame. A car moves towards negative y, so "distance driven" is how
far its y has dropped below the start line.

For a more realistic vehicle model see ``sdcar.control.bicycle``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from ..geometry import Point, polys_intersect
from ..network import NeuralNetwork
from ..sensor import Segment, Sensor
from .bounds import Bounds

PROGRESS_EPSILON = 0.5
"""Forward movement in px that counts as progress (stall detection)."""


class ControlType(Enum):
    AI = "AI"
    DUMMY = "Dummy"
    MANUAL = "Manual"


@dataclass
class Controls:
    forward: bool = False
    left: bool = False
    right: bool = False
    reverse: bool = False


@dataclass(eq=False)
class Car:
    x: float
    y: float
    width: float = 30.0
    height: float = 50.0
    control_type: ControlType = ControlType.AI
    max_speed: float = 3.0

    speed: float = 0.0
    angle: float = 0.0
    acceleration: float = 0.2
    friction: float = 0.05
    turn_rate: float = 0.03

    damaged: bool = False
    retired_by: str | None = None
    controls: Controls = field(default_factory=Controls)
    sensor: Sensor | None = None
    brain: NeuralNetwork | None = None

    best_y: float = field(init=False)
    frames_since_progress: int = field(init=False, default=0)
    polygon: list[Point] = field(init=False)
    bounds: Bounds = field(init=False)

    # Traffic cars carry the lane and row they were spawned in.
    lane: int | None = None
    row: int | None = None

    def __post_init__(self) -> None:
        self.best_y = self.y
        if self.control_type is ControlType.DUMMY:
            self.controls.forward = True
        elif self.sensor is None:
            self.sensor = Sensor()
        if self.control_type is ControlType.AI and self.brain is None:
            assert self.sensor is not None
            self.brain = NeuralNetwork.random([self.sensor.ray_count, 6, 4])
        self._refresh_shape()

    @property
    def stalled(self) -> bool:
        return self.retired_by == "stalled"

    def update(
        self, road_borders: Sequence[Segment], traffic: Sequence[Car] = ()
    ) -> None:
        """One frame: move, check for a crash, then sense and think."""
        if not self.damaged:
            self._move()
            self._track_progress()
            self._refresh_shape()
            self.damaged = self._assess_damage(road_borders, traffic)
        # A car that is out never moves again, so sensing it is wasted work.
        if self.sensor is None or self.damaged:
            return
        nearby = self._nearby(traffic)
        self.sensor.update(
            self.x, self.y, self.angle, road_borders, [c.polygon for c in nearby]
        )
        if self.control_type is ControlType.AI and self.brain is not None:
            out = self.brain.feed_forward(self.sensor.inputs())
            self.controls.forward = bool(out[0])
            self.controls.left = bool(out[1])
            self.controls.right = bool(out[2])
            self.controls.reverse = bool(out[3])

    def check_stall(self, limit: int) -> bool:
        """Retire the car if it has not made progress for ``limit`` frames."""
        if self.damaged or self.frames_since_progress < limit:
            return False
        self.retire("stalled")
        return True

    def retire(self, reason: str) -> None:
        """Take the car out without a crash ("stalled" or "timeout")."""
        self.damaged = True
        self.retired_by = reason

    # -- internals ---------------------------------------------------------

    def _move(self) -> None:
        c = self.controls
        if c.forward:
            self.speed += self.acceleration
        if c.reverse:
            self.speed -= self.acceleration
        self.speed = min(self.speed, self.max_speed)
        self.speed = max(self.speed, -self.max_speed / 2)
        # Friction is applied after the clamp, exactly as in car.js. Swapping
        # the order changes top speed from 2.95 to 3 and breaks parity.
        if self.speed > 0:
            self.speed -= self.friction
        if self.speed < 0:
            self.speed += self.friction
        if abs(self.speed) < self.friction:
            self.speed = 0.0
        if self.speed != 0:
            flip = 1 if self.speed > 0 else -1
            if c.left:
                self.angle += self.turn_rate * flip
            if c.right:
                self.angle -= self.turn_rate * flip
        self.x -= math.sin(self.angle) * self.speed
        self.y -= math.cos(self.angle) * self.speed

    def _track_progress(self) -> None:
        if self.y < self.best_y - PROGRESS_EPSILON:
            self.best_y = self.y
            self.frames_since_progress = 0
        else:
            self.frames_since_progress += 1

    def _refresh_shape(self) -> None:
        self.polygon = self._create_polygon()
        self.bounds = Bounds.of(self.polygon)

    def _create_polygon(self) -> list[Point]:
        rad = math.hypot(self.width, self.height) / 2
        alpha = math.atan2(self.width, self.height)
        corners = (
            self.angle - alpha,
            self.angle + alpha,
            math.pi + self.angle - alpha,
            math.pi + self.angle + alpha,
        )
        return [
            Point(self.x - math.sin(a) * rad, self.y - math.cos(a) * rad)
            for a in corners
        ]

    def _assess_damage(
        self, road_borders: Sequence[Segment], traffic: Sequence[Car]
    ) -> bool:
        for border in road_borders:
            if polys_intersect(self.polygon, border):
                return True
        for other in traffic:
            if other is self or not self.bounds.overlaps(other.bounds):
                continue
            if polys_intersect(self.polygon, other.polygon):
                return True
        return False

    def _nearby(self, traffic: Sequence[Car]) -> list[Car]:
        assert self.sensor is not None
        r = self.sensor.ray_length
        reach = Bounds(self.x - r, self.x + r, self.y - r, self.y + r)
        return [t for t in traffic if reach.overlaps(t.bounds)]
