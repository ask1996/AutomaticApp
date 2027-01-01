"""A spinning LiDAR simulated by casting rays at boxes and the road."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .scene import SceneObject


@dataclass(frozen=True)
class LidarConfig:
    channels: int = 32
    vertical_fov: tuple[float, float] = (-24.0, 4.0)  # degrees
    azimuth_steps: int = 720
    max_range: float = 80.0
    height: float = 1.8
    range_std: float = 0.02
    dropout: float = 0.02

    def __post_init__(self) -> None:
        if self.channels < 1 or self.azimuth_steps < 4:
            raise ValueError("the scanner needs at least 1 channel and 4 steps")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


@dataclass
class PointCloud:
    """Points in the vehicle frame with return strength and ring number."""

    points: np.ndarray
    intensity: np.ndarray
    ring: np.ndarray
    labels: np.ndarray  # ground truth: -1 for road, else index of the object

    def __len__(self) -> int:
        return len(self.points)

    def select(self, mask: np.ndarray) -> PointCloud:
        return PointCloud(
            self.points[mask], self.intensity[mask], self.ring[mask], self.labels[mask]
        )


def ray_box_distance(
    origin: np.ndarray, directions: np.ndarray, obj: SceneObject
) -> np.ndarray:
    """Distance along each ray to an upright box, inf for a miss (slab test)."""
    c, s = math.cos(obj.yaw), math.sin(obj.yaw)
    turn = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    center = np.array([obj.x, obj.y, obj.height / 2])
    half = np.array([obj.length, obj.width, obj.height]) / 2
    o = turn @ (origin - center)
    d = directions @ turn.T
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    a, b = (-half - o) / d, (half - o) / d
    enter = np.minimum(a, b).max(axis=-1)
    leave = np.maximum(a, b).min(axis=-1)
    return np.where((leave >= enter) & (enter > 0), enter, np.inf)


@dataclass
class Lidar:
    config: LidarConfig = field(default_factory=LidarConfig)
    seed: int = 0

    def __post_init__(self) -> None:
        cfg = self.config
        self.rng = np.random.default_rng(self.seed)
        azimuth = np.linspace(-math.pi, math.pi, cfg.azimuth_steps, endpoint=False)
        elevation = np.radians(np.linspace(*cfg.vertical_fov, cfg.channels))
        el, az = np.meshgrid(elevation, azimuth, indexing="ij")
        self.directions = np.stack(
            [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1
        ).reshape(-1, 3)
        self.rings = np.repeat(np.arange(cfg.channels), cfg.azimuth_steps)

    def scan(
        self, objects: Sequence[SceneObject], slope: tuple[float, float] = (0.0, 0.0)
    ) -> PointCloud:
        """One full turn. ``slope`` tilts the road: rise per metre in x and y."""
        cfg = self.config
        origin = np.array([0.0, 0.0, cfg.height])
        d = self.directions
        normal = np.array([-slope[0], -slope[1], 1.0])
        toward = d @ normal
        falling = toward < -1e-6
        distance = np.where(
            falling, -cfg.height / np.where(falling, toward, -1.0), np.inf
        )
        labels = np.full(len(d), -1)
        for index, obj in enumerate(objects):
            t = ray_box_distance(origin, d, obj)
            closer = t < distance
            distance = np.where(closer, t, distance)
            labels[closer] = index
        hit = distance < cfg.max_range
        hit &= self.rng.random(len(d)) >= cfg.dropout
        r = distance[hit]
        r = r + self.rng.normal(0, cfg.range_std, len(r))
        points = origin + d[hit] * r[:, None]
        base = np.where(labels[hit] >= 0, 0.7, 0.25)
        intensity = np.clip(base * np.exp(-r / 60) * 1.2, 0, 1)
        return PointCloud(points, intensity, self.rings[hit], labels[hit])


def merge_clouds(
    clouds: Sequence[PointCloud], motions: Sequence[tuple[float, float, float]]
) -> PointCloud:
    """Stack scans in the newest car frame.

    ``motions[i]`` is the pose (x, y, yaw) of scan ``i``'s car frame seen
    from the newest one. Without this, parked cars would smear.
    """
    if len(clouds) != len(motions):
        raise ValueError("need one motion per scan")
    moved = []
    for cloud, (x, y, yaw) in zip(clouds, motions, strict=True):
        c, s = math.cos(yaw), math.sin(yaw)
        turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        moved.append(cloud.points @ turn + [x, y, 0])
    return PointCloud(
        np.vstack(moved),
        np.concatenate([c.intensity for c in clouds]),
        np.concatenate([c.ring for c in clouds]),
        np.concatenate([c.labels for c in clouds]),
    )
