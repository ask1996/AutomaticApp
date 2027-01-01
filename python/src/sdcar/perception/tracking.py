"""Multi-object tracking with an interacting multiple model filter.

Each object is followed by three Kalman filters at once: driving straight,
turning, and standing nearly still. The filters share information every
step, and their probabilities say which motion fits best. A single
constant-velocity filter lags in a bend and jitters when a car is parked.

State of every filter: ``[x, y, speed, yaw, yaw_rate]``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .assignment import gated_assignment
from .pointcloud import OrientedBox

CHI2_2DOF_99 = 9.21


def wrap(angle: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(angle) + math.pi) % (2 * math.pi) - math.pi


def ctrv_step(state: np.ndarray, dt: float) -> np.ndarray:
    """Constant turn rate and velocity, for states of shape (..., 5)."""
    x, y, v, yaw, w = np.moveaxis(state, -1, 0)
    turning = np.abs(w) > 1e-4
    safe = np.where(turning, w, 1.0)
    end = yaw + w * dt
    dx = np.where(turning, v / safe * (np.sin(end) - np.sin(yaw)), v * np.cos(yaw) * dt)
    dy = np.where(turning, v / safe * (np.cos(yaw) - np.cos(end)), v * np.sin(yaw) * dt)
    return np.stack([x + dx, y + dy, v, end, w], axis=-1)


@dataclass
class MotionModel:
    name: str
    accel_std: float
    yaw_accel_std: float
    turning: bool = True
    parked: bool = False

    def propagate(self, points: np.ndarray, dt: float) -> np.ndarray:
        points = points.copy()
        if not self.turning:
            points[:, 4] = 0.0
        if self.parked:
            points[:, 2] *= math.exp(-dt / 0.3)
        return ctrv_step(points, dt)

    def noise(self, yaw: float, dt: float) -> np.ndarray:
        c, s = math.cos(yaw), math.sin(yaw)
        push = np.array([dt**2 / 2 * c, dt**2 / 2 * s, dt, 0, 0])
        twist = np.array([0, 0, 0, dt**2 / 2, dt])
        q = self.accel_std**2 * np.outer(push, push)
        q = q + self.yaw_accel_std**2 * np.outer(twist, twist)
        return q + np.diag([1e-4, 1e-4, 1e-4, 1e-5, 1e-5])


DEFAULT_MODELS = (
    MotionModel("straight", 1.5, 0.05, turning=False),
    MotionModel("turn", 1.5, 0.8),
    MotionModel("parked", 0.3, 0.05, turning=False, parked=True),
)


class UnscentedFilter:
    """Unscented Kalman filter for one motion model."""

    def __init__(self, x: np.ndarray, cov: np.ndarray, model: MotionModel) -> None:
        self.x, self.cov, self.model = x.copy(), cov.copy(), model

    def _sigma_points(self) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.x)
        kappa = 3.0 - n + 2.5
        spread = n + kappa
        jitter = 1e-9 * np.eye(n)
        try:
            root = np.linalg.cholesky(spread * (self.cov + jitter))
        except np.linalg.LinAlgError:
            values, vectors = np.linalg.eigh(self.cov)
            self.cov = (vectors * np.maximum(values, 1e-8)) @ vectors.T
            root = np.linalg.cholesky(spread * (self.cov + jitter))
        points = np.vstack([self.x, self.x + root.T, self.x - root.T])
        weights = np.full(2 * n + 1, 1 / (2 * spread))
        weights[0] = kappa / spread
        return points, weights

    def predict(self, dt: float) -> None:
        points, weights = self._sigma_points()
        moved = self.model.propagate(points, dt)
        # Average the headings around the centre point so +pi and -pi agree.
        moved[:, 3] = moved[0, 3] + wrap(moved[:, 3] - moved[0, 3])
        mean = weights @ moved
        diff = moved - mean
        self.x = mean
        self.x[3] = wrap(self.x[3])
        self.cov = (diff * weights[:, None]).T @ diff
        self.cov += self.model.noise(float(mean[3]), dt)

    def innovation(self, z: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return z - self.x[:2], self.cov[:2, :2] + r

    def update(self, z: np.ndarray, r: np.ndarray) -> float:
        """Correct with a position; returns the measurement's likelihood."""
        y, s = self.innovation(z, r)
        solved = np.linalg.solve(s, y)
        nis = float(y @ solved)
        gain = np.linalg.solve(s, self.cov[:2]).T
        self.x = self.x + gain @ y
        self.x[3] = wrap(self.x[3])
        self.cov = self.cov - gain @ s @ gain.T
        self.cov = (self.cov + self.cov.T) / 2
        size = 2 * math.pi * math.sqrt(max(np.linalg.det(s), 1e-18))
        return max(math.exp(-nis / 2) / size, 1e-30)

    def update_yaw(self, yaw: float, std: float) -> None:
        """Use a box's heading; a box can't tell front from back."""
        error = float(wrap(yaw - self.x[3]))
        if abs(error) > math.pi / 2:
            error = float(wrap(error + math.pi))
        s = self.cov[3, 3] + std**2
        gain = self.cov[:, 3] / s
        self.x = self.x + gain * error
        self.x[3] = wrap(self.x[3])
        self.cov = self.cov - np.outer(gain, gain) * s


@dataclass
class IMMFilter:
    filters: list[UnscentedFilter]
    probabilities: np.ndarray
    transition: np.ndarray

    @classmethod
    def start(
        cls,
        position: Sequence[float],
        yaw: float = 0.0,
        speed: float = 0.0,
        models: Sequence[MotionModel] = DEFAULT_MODELS,
    ) -> IMMFilter:
        x = np.array([position[0], position[1], speed, yaw, 0.0])
        cov = np.diag([0.5, 0.5, 100.0, 1.0, 0.05])
        n = len(models)
        stay = 0.94
        transition = np.full((n, n), (1 - stay) / max(n - 1, 1))
        np.fill_diagonal(transition, stay)
        filters = [UnscentedFilter(x, cov, m) for m in models]
        return cls(filters, np.full(n, 1 / n), transition)

    def predict(self, dt: float) -> None:
        self._mix()
        for f in self.filters:
            f.predict(dt)

    def _mix(self) -> None:
        predicted = self.probabilities @ self.transition
        states = np.array([f.x for f in self.filters])
        covs = np.array([f.cov for f in self.filters])
        for j, f in enumerate(self.filters):
            weights = self.transition[:, j] * self.probabilities / predicted[j]
            f.x, f.cov = _merge(states, covs, weights)
        self.probabilities = predicted

    def update(self, z: np.ndarray, r: np.ndarray, yaw: float | None = None) -> None:
        likelihood = np.array([f.update(z, r) for f in self.filters])
        if yaw is not None:
            for f in self.filters:
                f.update_yaw(yaw, 0.15)
        p = self.probabilities * likelihood
        self.probabilities = np.maximum(p / p.sum(), 1e-3)
        self.probabilities /= self.probabilities.sum()

    @property
    def state(self) -> np.ndarray:
        return self.combined()[0]

    def combined(self) -> tuple[np.ndarray, np.ndarray]:
        return _merge(
            np.array([f.x for f in self.filters]),
            np.array([f.cov for f in self.filters]),
            self.probabilities,
        )

    @property
    def mode(self) -> str:
        return self.filters[int(self.probabilities.argmax())].model.name


def _merge(
    states: np.ndarray, covs: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of a weighted mix of Gaussians."""
    states = states.copy()
    ref = states[int(weights.argmax()), 3]
    states[:, 3] = ref + wrap(states[:, 3] - ref)
    mean = weights @ states
    diff = states - mean
    cov = np.einsum("i,ijk->jk", weights, covs)
    cov = cov + (diff * weights[:, None]).T @ diff
    mean[3] = wrap(mean[3])
    return mean, cov


@dataclass
class Track:
    track_id: int
    filter: IMMFilter
    length: float
    width: float
    height: float
    kind: str
    hits: int = 1
    missed: int = 0
    age: int = 1
    confirmed: bool = False
    last_z: np.ndarray | None = None
    votes: dict[str, int] = field(default_factory=dict)

    @property
    def position(self) -> tuple[float, float]:
        s = self.filter.state
        return float(s[0]), float(s[1])

    @property
    def speed(self) -> float:
        return float(self.filter.state[2])

    @property
    def yaw(self) -> float:
        return float(self.filter.state[3])

    def as_box(self) -> OrientedBox:
        x, y = self.position
        return OrientedBox(
            x,
            y,
            self.yaw,
            self.length,
            self.width,
            height=self.height,
            kind=self.kind,
            score=1.0 if self.confirmed else 0.5,
        )

    def forecast(self, horizon: float, dt: float = 0.2) -> np.ndarray:
        """Expected (x, y) path assuming the current motion goes on."""
        state = self.filter.state
        times = np.arange(dt, horizon + dt / 2, dt)
        states = np.repeat(state[None], len(times), axis=0)
        return np.array(
            [ctrv_step(s, t)[:2] for s, t in zip(states, times, strict=True)]
        )


@dataclass(frozen=True)
class TrackerConfig:
    position_std: float = 0.35
    gate: float = CHI2_2DOF_99 * 1.6
    confirm_hits: int = 3
    max_missed: int = 5
    max_missed_tentative: int = 1


class MultiObjectTracker:
    """Keeps an identity for every object from frame to frame."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self.tracks: list[Track] = []
        self._next_id = 1

    def step(self, detections: Sequence[OrientedBox], dt: float) -> list[Track]:
        """Advance by ``dt`` with this frame's boxes; returns confirmed tracks."""
        if dt <= 0:
            raise ValueError("dt must be positive")
        for track in self.tracks:
            track.filter.predict(dt)
            track.age += 1
        r = np.eye(2) * self.config.position_std**2
        cost = self._costs(detections, r)
        matches, lost, new = gated_assignment(cost, self.config.gate)
        for i, j in matches:
            self._correct(self.tracks[i], detections[j], r, dt)
        for i in lost:
            self.tracks[i].missed += 1
        for j in new:
            self._start(detections[j])
        self.tracks = [t for t in self.tracks if not self._dead(t)]
        return [t for t in self.tracks if t.confirmed]

    def _costs(self, detections: Sequence[OrientedBox], r: np.ndarray) -> np.ndarray:
        cost = np.full((len(self.tracks), len(detections)), np.inf)
        for i, track in enumerate(self.tracks):
            mean, cov = track.filter.combined()
            s_inv = np.linalg.inv(cov[:2, :2] + r)
            for j, box in enumerate(detections):
                y = np.array([box.x, box.y]) - mean[:2]
                if y @ y > 400:
                    continue
                size = abs(box.height - track.height) / max(track.height, 0.5)
                cost[i, j] = y @ s_inv @ y + size
        return cost

    def _correct(
        self, track: Track, box: OrientedBox, r: np.ndarray, dt: float
    ) -> None:
        z = np.array([box.x, box.y])
        if track.hits == 1 and track.last_z is not None:
            self._seed_velocity(track, z, dt)
        moving = track.speed > 2.0
        long_enough = box.length > 1.5 * box.width
        track.filter.update(z, r, box.yaw if long_enough and moving else None)
        track.hits += 1
        track.missed = 0
        track.last_z = z
        blend = 0.2
        track.length += blend * (box.length - track.length)
        track.width += blend * (box.width - track.width)
        track.height += blend * (box.height - track.height)
        track.votes[box.kind] = track.votes.get(box.kind, 0) + 1
        track.kind = max(track.votes, key=lambda kind: track.votes[kind])
        if track.hits >= self.config.confirm_hits:
            track.confirmed = True

    @staticmethod
    def _seed_velocity(track: Track, z: np.ndarray, dt: float) -> None:
        """Two positions give a first guess of speed and direction."""
        step = z - track.last_z
        speed = float(np.hypot(*step)) / dt
        heading = math.atan2(step[1], step[0])
        for f in track.filter.filters:
            f.x[2] = speed
            if speed > 1.0:
                f.x[3] = heading
            f.cov = np.diag([0.5, 0.5, 16.0, 0.3, 0.05])
            f.x[:2] = z

    def _start(self, box: OrientedBox) -> None:
        track = Track(
            self._next_id,
            IMMFilter.start((box.x, box.y), box.yaw),
            box.length,
            box.width,
            box.height,
            box.kind,
            last_z=np.array([box.x, box.y]),
            votes={box.kind: 1},
        )
        self._next_id += 1
        self.tracks.append(track)

    def _dead(self, track: Track) -> bool:
        limit = self.config.max_missed
        if not track.confirmed:
            limit = self.config.max_missed_tentative
        return track.missed > limit
