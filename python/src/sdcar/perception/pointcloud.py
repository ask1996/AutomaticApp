"""From a raw point cloud to oriented boxes.

Steps: thin out the points, find the road, group what stands on it, and
fit a box to each group.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .signals import convex_hull


def voxel_downsample(points: np.ndarray, size: float) -> np.ndarray:
    """One point, the mean, per occupied cube of side ``size``."""
    if size <= 0:
        raise ValueError("voxel size must be positive")
    if len(points) == 0:
        return points.copy()
    keys = np.floor(points / size).astype(np.int64)
    _, inverse, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )
    inverse = inverse.ravel()
    sums = np.column_stack(
        [np.bincount(inverse, weights=points[:, i]) for i in range(points.shape[1])]
    )
    return sums / counts[:, None]


@dataclass
class _Node:
    axis: int
    split: float
    left: int
    right: int
    start: int
    end: int


class KDTree:
    """k-d tree with leaves of a few points, queried one point at a time."""

    def __init__(self, points: np.ndarray, leaf_size: int = 16) -> None:
        self.points = np.asarray(points, dtype=float)
        if self.points.ndim != 2:
            raise ValueError("points must be a 2-D array")
        self.leaf_size = max(1, leaf_size)
        self.order = np.arange(len(self.points))
        self.nodes: list[_Node] = []
        if len(self.points):
            self._build(0, len(self.points))
        self._sorted = self.points[self.order]

    def _build(self, start: int, end: int) -> int:
        index = len(self.nodes)
        members = self.order[start:end]
        self.nodes.append(_Node(-1, 0.0, -1, -1, start, end))
        if end - start <= self.leaf_size:
            return index
        spread = np.ptp(self.points[members], axis=0)
        axis = int(spread.argmax())
        if spread[axis] == 0:
            return index
        middle = (end - start) // 2
        part = np.argpartition(self.points[members, axis], middle)
        self.order[start:end] = members[part]
        node = self.nodes[index]
        node.axis = axis
        node.split = float(self.points[self.order[start + middle], axis])
        node.left = self._build(start, start + middle)
        node.right = self._build(start + middle, end)
        return index

    def query(self, point: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Distances and indices of the ``k`` nearest points."""
        if not self.nodes:
            return np.zeros(0), np.zeros(0, dtype=int)
        point = np.asarray(point, dtype=float)
        best_d = np.zeros(0)
        best_i = np.zeros(0, dtype=int)
        stack = [(0, 0.0)]
        while stack:
            index, gap = stack.pop()
            if len(best_d) == k and gap >= best_d[-1]:
                continue
            node = self.nodes[index]
            if node.axis < 0:
                local = self._sorted[node.start : node.end]
                d = ((local - point) ** 2).sum(axis=1)
                best_d = np.concatenate([best_d, d])
                best_i = np.concatenate([best_i, self.order[node.start : node.end]])
                pick = np.argsort(best_d, kind="stable")[:k]
                best_d, best_i = best_d[pick], best_i[pick]
                continue
            delta = point[node.axis] - node.split
            near, far = (
                (node.left, node.right) if delta < 0 else (node.right, node.left)
            )
            stack.append((far, max(gap, delta * delta)))
            stack.append((near, gap))
        return np.sqrt(best_d), best_i

    def within(self, point: np.ndarray, radius: float) -> np.ndarray:
        """Indices of all points no farther than ``radius``."""
        out = []
        stack = [0] if self.nodes else []
        while stack:
            node = self.nodes[stack.pop()]
            if node.axis < 0:
                d = ((self._sorted[node.start : node.end] - point) ** 2).sum(axis=1)
                out.append(self.order[node.start : node.end][d <= radius * radius])
                continue
            delta = point[node.axis] - node.split
            if delta <= radius:
                stack.append(node.left)
            if delta >= -radius:
                stack.append(node.right)
        return np.concatenate(out) if out else np.zeros(0, dtype=int)


@dataclass(frozen=True)
class Plane:
    """``normal . p + d = 0`` with the normal pointing up."""

    normal: tuple[float, float, float]
    d: float

    def height(self, points: np.ndarray) -> np.ndarray:
        return points @ np.array(self.normal) + self.d


def fit_plane(points: np.ndarray) -> Plane:
    center = points.mean(axis=0)
    normal = np.linalg.svd(points - center, full_matrices=False)[2][-1]
    if normal[2] < 0:
        normal = -normal
    return Plane(tuple(float(n) for n in normal), float(-normal @ center))


def ransac_ground(
    points: np.ndarray,
    threshold: float = 0.12,
    iterations: int = 120,
    max_tilt_deg: float = 15.0,
    seed: int = 0,
) -> tuple[Plane, np.ndarray]:
    """The road plane and a mask of the points on it.

    The tilt limit stops the side of a long truck from winning.
    """
    if len(points) < 3:
        raise ValueError("need at least three points")
    rng = np.random.default_rng(seed)
    # Samples come from the lower points; most of those are road.
    low = np.flatnonzero(points[:, 2] <= np.quantile(points[:, 2], 0.7))
    if len(low) < 3:
        low = np.arange(len(points))
    min_up = math.cos(math.radians(max_tilt_deg))
    best = np.zeros(len(points), dtype=bool)
    for _ in range(iterations):
        a, b, c = points[rng.choice(low, 3, replace=False)]
        normal = np.cross(b - a, c - a)
        size = np.linalg.norm(normal)
        if size < 1e-6:
            continue
        normal = normal / size
        if abs(normal[2]) < min_up:
            continue
        inliers = np.abs((points - a) @ normal) < threshold
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < 3:
        raise ValueError("no road plane found")
    plane = fit_plane(points[best])
    return plane, np.abs(plane.height(points)) < threshold


def polar_ground_filter(
    points: np.ndarray,
    sectors: int = 72,
    ring_size: float = 2.0,
    max_slope: float = 0.12,
    tolerance: float = 0.15,
    start_height: float = 0.0,
) -> np.ndarray:
    """Mask of road points, following the road outward sector by sector.

    One plane can't describe a road that dips or climbs. Here the road
    height may change slowly with distance.
    """
    r = np.hypot(points[:, 0], points[:, 1])
    angle = np.arctan2(points[:, 1], points[:, 0])
    sector = ((angle + math.pi) / (2 * math.pi) * sectors).astype(int) % sectors
    ring = (r / ring_size).astype(int)
    ground = np.zeros(len(points), dtype=bool)
    order = np.lexsort((ring, sector))
    if len(order) == 0:
        return ground
    key = sector[order] * (ring.max() + 1) + ring[order]
    cuts = np.flatnonzero(np.diff(key)) + 1
    height, last_r, last_sector = start_height, 0.0, -1
    for group in np.split(order, cuts):
        if sector[group[0]] != last_sector:
            height, last_r, last_sector = start_height, 0.0, sector[group[0]]
        here = r[group].mean()
        allowed = max_slope * max(here - last_r, ring_size / 2)
        z = points[group, 2]
        lowest = np.quantile(z, 0.1)
        if abs(lowest - height) <= allowed + tolerance:
            height, last_r = float(lowest), float(here)
        limit = height + tolerance + max_slope * abs(here - last_r)
        ground[group] = z <= limit
    return ground


def dbscan(points: np.ndarray, radius: float, min_points: int) -> np.ndarray:
    """Density clustering; label -1 means noise. Uses a hash grid, not O(n^2)."""
    n = len(points)
    labels = np.full(n, -1)
    if n == 0:
        return labels
    keys = np.floor(points / radius).astype(np.int64)
    cells: dict[tuple[int, ...], list[int]] = {}
    for i, key in enumerate(map(tuple, keys.tolist())):
        cells.setdefault(key, []).append(i)
    members = {key: np.array(value) for key, value in cells.items()}
    dim = points.shape[1]
    steps = np.stack(np.meshgrid(*[[-1, 0, 1]] * dim), axis=-1).reshape(-1, dim)
    around: dict[tuple[int, ...], np.ndarray] = {}
    for key in members:
        near = [members.get(tuple(k)) for k in (np.array(key) + steps).tolist()]
        around[key] = np.concatenate([m for m in near if m is not None])

    def neighbours(i: int) -> np.ndarray:
        candidates = around[tuple(keys[i].tolist())]
        d = ((points[candidates] - points[i]) ** 2).sum(axis=1)
        return candidates[d <= radius * radius]

    visited = np.zeros(n, dtype=bool)
    cluster = 0
    for seed in range(n):
        if visited[seed]:
            continue
        visited[seed] = True
        near = neighbours(seed)
        if len(near) < min_points:
            continue
        labels[seed] = cluster
        queue = deque(near.tolist())
        while queue:
            j = queue.popleft()
            if labels[j] == -1:
                labels[j] = cluster
            if visited[j]:
                continue
            visited[j] = True
            more = neighbours(j)
            if len(more) >= min_points:
                queue.extend(k for k in more.tolist() if not visited[k])
        cluster += 1
    return labels


@dataclass(frozen=True)
class OrientedBox:
    """An upright box; ``z`` is the height of its underside."""

    x: float
    y: float
    yaw: float
    length: float
    width: float
    z: float = 0.0
    height: float = 1.5
    score: float = 1.0
    kind: str = "car"

    def footprint(self) -> np.ndarray:
        dx, dy = self.length / 2, self.width / 2
        local = np.array([[dx, dy], [-dx, dy], [-dx, -dy], [dx, -dy]])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return local @ np.array([[c, s], [-s, c]]) + [self.x, self.y]


def fit_l_shape(xy: np.ndarray, step_deg: float = 1.0) -> tuple[float, ...]:
    """Best rectangle round points that show one or two sides of a car.

    A scanner sees an L, not a full outline, so the principal axis of the
    points is tilted. Instead, try every heading and score how close the
    points lie to the rectangle's edges (Zhang et al. 2017).
    """
    hull_points = xy if len(xy) < 400 else xy[:: len(xy) // 400 + 1]
    best_score, best_angle = -math.inf, 0.0
    for angle in np.radians(np.arange(0.0, 90.0, step_deg)):
        c, s = math.cos(angle), math.sin(angle)
        a = hull_points @ np.array([c, s])
        b = hull_points @ np.array([-s, c])
        da = np.minimum(a.max() - a, a - a.min())
        db = np.minimum(b.max() - b, b - b.min())
        score = float((1.0 / np.maximum(np.minimum(da, db), 0.05)).sum())
        if score > best_score:
            best_score, best_angle = score, float(angle)
    c, s = math.cos(best_angle), math.sin(best_angle)
    a, b = xy @ np.array([c, s]), xy @ np.array([-s, c])
    ca, cb = (a.max() + a.min()) / 2, (b.max() + b.min()) / 2
    x, y = ca * c - cb * s, ca * s + cb * c
    size_a, size_b = float(np.ptp(a)), float(np.ptp(b))
    if size_a >= size_b:
        return x, y, best_angle, size_a, size_b
    return x, y, best_angle + math.pi / 2, size_b, size_a


def _grow_away(
    x: float,
    y: float,
    yaw: float,
    size: tuple[float, float],
    minimum: tuple[float, float],
) -> tuple[float, float, float, float]:
    """Extend a partly seen box to a minimum size, away from the sensor."""
    length, width = size
    c, s = math.cos(yaw), math.sin(yaw)
    grow_l, grow_w = max(minimum[0] - length, 0.0), max(minimum[1] - width, 0.0)
    along = 1.0 if x * c + y * s >= 0 else -1.0
    across = 1.0 if -x * s + y * c >= 0 else -1.0
    x += (along * grow_l * c - across * grow_w * s) / 2
    y += (along * grow_l * s + across * grow_w * c) / 2
    return x, y, length + grow_l, width + grow_w


def _without_roof(points: np.ndarray, top: float) -> np.ndarray:
    """Drop hits on the roof; they lie inside the outline, not on it."""
    sides = points[points[:, 2] < 0.93 * top]
    return sides if len(sides) else points


def _one_vehicle(big: np.ndarray, small: np.ndarray) -> bool:
    """Do two pieces trace the outline of a single vehicle-sized box?"""
    top = max(float(big[:, 2].max()), float(small[:, 2].max()))
    big, small = _without_roof(big, top), _without_roof(small, top)
    both = np.vstack([big, small])
    x, y, yaw, length, width = fit_l_shape(both[:, :2], step_deg=2.0)
    if length > 9.5 or width > 2.8:
        return False
    # The joint box must point the way the larger piece does. Two rear
    # bumpers side by side would otherwise pass as one diagonal car.
    _, _, big_yaw, big_length, _ = fit_l_shape(big[:, :2], step_deg=2.0)
    turned = abs((yaw - big_yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    if big_length > 0.8 and turned > math.radians(8):
        return False
    c, s = math.cos(yaw), math.sin(yaw)
    # Sides only break up when seen at a shallow angle. A long shape square
    # to the line of sight is two vehicles abreast.
    if length > 2.7 and abs(x * c + y * s) < 0.7 * math.hypot(x, y):
        return False
    dx, dy = both[:, 0] - x, both[:, 1] - y
    along, across = dx * c + dy * s, -dx * s + dy * c
    # The added piece has to be part of one side. A piece as wide as the
    # box is the back of the next car in the queue.
    if np.ptp(across[len(big) :]) > 0.5:
        return False
    edge = np.minimum(length / 2 - np.abs(along), width / 2 - np.abs(across))
    return bool((edge < 0.25).mean() > 0.85)


def join_fragments(groups: list[np.ndarray], max_gap: float = 6.0) -> list[np.ndarray]:
    """Put a vehicle back together when its side came out in pieces.

    A side seen at a shallow angle returns only a few points per ring, with
    gaps of metres between rings, so clustering splits it. Two pieces are
    joined when together they still trace the outline of one vehicle.
    """
    groups = sorted(groups, key=len, reverse=True)
    joined = True
    while joined:
        joined = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                a, b = groups[i], groups[j]
                low = np.maximum(a[:, :2].min(axis=0), b[:, :2].min(axis=0))
                high = np.minimum(a[:, :2].max(axis=0), b[:, :2].max(axis=0))
                if np.linalg.norm(np.maximum(low - high, 0)) > max_gap:
                    continue
                if _one_vehicle(a, b):
                    groups[i] = np.vstack([a, b])
                    groups.pop(j)
                    joined = True
                    break
            if joined:
                break
    return groups


@dataclass(frozen=True)
class ClusterConfig:
    voxel: float = 0.15
    radius: float = 0.8
    min_points: int = 4
    min_height: float = 0.3
    max_height: float = 4.5
    max_length: float = 14.0
    max_range: float = 60.0


@dataclass
class LidarDetector:
    """Ground removal, clustering and box fitting in one call."""

    config: ClusterConfig = field(default_factory=ClusterConfig)

    def detect(self, points: np.ndarray) -> list[OrientedBox]:
        cfg = self.config
        near = points[np.hypot(points[:, 0], points[:, 1]) < cfg.max_range]
        if len(near) < 10:
            return []
        plane, _ = ransac_ground(near)
        height = plane.height(near)
        keep = (height > 0.2) & (height < cfg.max_height)
        above = np.column_stack([near[keep, :2], height[keep]])
        above = voxel_downsample(above, cfg.voxel)
        labels = dbscan(above[:, :2], cfg.radius, cfg.min_points)
        groups = [above[labels == i] for i in range(labels.max(initial=-1) + 1)]
        boxes = []
        for group in join_fragments(groups):
            box = self._box(group)
            if box is not None:
                boxes.append(box)
        return boxes

    def _box(self, points: np.ndarray) -> OrientedBox | None:
        cfg = self.config
        top = float(points[:, 2].max())
        if top < cfg.min_height or len(points) < cfg.min_points:
            return None
        x, y, yaw, length, width = fit_l_shape(points[:, :2])
        if length > cfg.max_length:
            return None
        kind = self._classify(length, width, top)
        if kind in ("car", "truck") and length < 2.7 and width < 0.7:
            # Only the rear is visible, and that is the short side.
            yaw += math.pi / 2
            length, width = width, length
        if kind == "pedestrian":
            minimum = (0.4, 0.4)
        elif kind == "truck":
            minimum = (7.0, 2.4)
        else:
            minimum = (4.2, 1.7) if kind == "car" else (1.6, 0.5)
        x, y, length, width = _grow_away(x, y, yaw, (length, width), minimum)
        yaw = math.atan2(math.sin(2 * yaw), math.cos(2 * yaw)) / 2
        score = min(1.0, len(points) / 40)
        return OrientedBox(x, y, yaw, length, width, 0.0, top, score, kind)

    @staticmethod
    def _classify(length: float, width: float, height: float) -> str:
        if length < 1.1 and height > 1.0:
            return "pedestrian"
        if length < 2.3 and width < 0.9 and height > 1.55:
            return "cyclist"
        if height > 2.2 or length > 6.5:
            return "truck"
        return "car"


def drivable_area(
    points: np.ndarray,
    ground: np.ndarray,
    resolution: float = 0.5,
    extent: float = 40.0,
) -> np.ndarray:
    """Grid of what is known to be free: 1 free, 0 unknown, -1 blocked.

    Row index grows with x and column index with y, both from -extent.
    """
    n = int(2 * extent / resolution)
    cells = np.floor((points[:, :2] + extent) / resolution).astype(int)
    ok = ((cells >= 0) & (cells < n)).all(axis=1)
    free = np.zeros((n, n), dtype=int)
    blocked = np.zeros((n, n), dtype=int)
    on_road, off_road = ok & ground, ok & ~ground
    np.add.at(free, tuple(cells[on_road].T), 1)
    np.add.at(blocked, tuple(cells[off_road].T), 1)
    out = np.where(free > 0, 1, 0)
    return np.where(blocked >= 2, -1, out)


def outline(points: np.ndarray) -> np.ndarray:
    """Convex outline of a group seen from above."""
    return convex_hull(points[:, :2])
