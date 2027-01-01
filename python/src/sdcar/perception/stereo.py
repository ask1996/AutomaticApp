"""Depth from two cameras, and motion between two frames.

Stereo uses the census transform with semi-global matching: each pixel's
matching cost is smoothed along several directions so that flat asphalt,
which has little texture of its own, borrows depth from its neighbours.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .camera import Camera, Intrinsics, bilinear_sample
from .filters import box_filter, pyramid, sobel, to_gray


def census_transform(gray: np.ndarray, radius: int = 2) -> np.ndarray:
    """Bit string per pixel: is each neighbour darker than the centre?

    Only the order of brightness matters, so the two cameras may have
    different exposure.
    """
    padded = np.pad(gray, radius, mode="edge")
    h, w = gray.shape
    code = np.zeros(gray.shape, dtype=np.uint64)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr == 0 and dc == 0:
                continue
            shifted = padded[
                radius + dr : radius + dr + h, radius + dc : radius + dc + w
            ]
            code = (code << np.uint64(1)) | (shifted < gray).astype(np.uint64)
    return code


def popcount(values: np.ndarray) -> np.ndarray:
    """Number of set bits in each 64-bit value."""
    v = values.astype(np.uint64)
    m1 = np.uint64(0x5555555555555555)
    m2 = np.uint64(0x3333333333333333)
    m4 = np.uint64(0x0F0F0F0F0F0F0F0F)
    v = v - ((v >> np.uint64(1)) & m1)
    v = (v & m2) + ((v >> np.uint64(2)) & m2)
    v = (v + (v >> np.uint64(4))) & m4
    for shift in (8, 16, 32):
        v = v + (v >> np.uint64(shift))
    return (v & np.uint64(0x7F)).astype(np.int32)


def matching_cost(
    left: np.ndarray, right: np.ndarray, max_disparity: int
) -> np.ndarray:
    """Census distance for every pixel and disparity, shape (h, w, d)."""
    a, b = census_transform(left), census_transform(right)
    h, w = left.shape
    cost = np.full((h, w, max_disparity), 24, dtype=np.int32)
    for d in range(max_disparity):
        cost[:, d:, d] = popcount(a[:, d:] ^ b[:, : w - d])
    return cost


def _aggregate(cost: np.ndarray, dr: int, dc: int, p1: int, p2: int) -> np.ndarray:
    """Semi-global smoothing along one direction."""
    h, w, n = cost.shape
    out = np.zeros_like(cost)
    vertical = dr != 0
    steps = h if vertical else w
    forward = dr > 0 or (dr == 0 and dc > 0)
    order = range(steps) if forward else range(steps - 1, -1, -1)
    previous: np.ndarray | None = None
    for i in order:
        current = cost[i] if vertical else cost[:, i]
        if previous is None:
            line = current.copy()
        else:
            prev = previous
            if vertical and dc != 0:
                prev = np.roll(previous, dc, axis=0)
                edge = 0 if dc > 0 else -1
                prev[edge] = current[edge]
            best = prev.min(axis=1, keepdims=True)
            up = np.full_like(prev, 1 << 20)
            down = np.full_like(prev, 1 << 20)
            up[:, 1:] = prev[:, :-1] + p1
            down[:, : n - 1] = prev[:, 1:] + p1
            jump = np.minimum(np.minimum(prev, up), np.minimum(down, best + p2))
            line = current + jump - best
        if vertical:
            out[i] = line
        else:
            out[:, i] = line
        previous = line
    return out


@dataclass(frozen=True)
class StereoMatcher:
    max_disparity: int = 48
    p1: int = 5
    p2: int = 40
    left_right_limit: float = 1.5

    def disparity(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Sub-pixel disparity of the left image; NaN where it can't be trusted."""
        left, right = to_gray(left), to_gray(right)
        if left.shape != right.shape:
            raise ValueError("both images must have the same size")
        cost = matching_cost(left, right, self.max_disparity)
        total = np.zeros_like(cost)
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1)):
            total += _aggregate(cost, dr, dc, self.p1, self.p2)
        best = total.argmin(axis=2)
        h, w = best.shape
        rows, cols = np.mgrid[0:h, 0:w]
        refined = best.astype(float)
        inner = (best > 0) & (best < self.max_disparity - 1)
        r, c, d = rows[inner], cols[inner], best[inner]
        c0, c1, c2 = total[r, c, d - 1], total[r, c, d], total[r, c, d + 1]
        curve = c0 - 2 * c1 + c2
        shift = np.where(curve > 0, (c0 - c2) / (2 * np.maximum(curve, 1)), 0.0)
        refined[inner] += np.clip(shift, -0.5, 0.5)
        # The same match seen from the right image must agree.
        from_right = np.full((h, w), 1 << 28)
        right_best = np.zeros((h, w), dtype=int)
        for disp in range(self.max_disparity):
            candidate = total[:, disp:, disp]
            better = candidate < from_right[:, : w - disp]
            from_right[:, : w - disp][better] = candidate[better]
            right_best[:, : w - disp][better] = disp
        partner = np.clip(cols - best, 0, w - 1)
        consistent = np.abs(right_best[rows, partner] - best) <= self.left_right_limit
        consistent &= cols >= best
        return np.where(consistent, refined, np.nan)


def disparity_to_depth(
    disparity: np.ndarray, intrinsics: Intrinsics, baseline: float
) -> np.ndarray:
    valid = np.isfinite(disparity) & (disparity > 0.3)
    return np.where(
        valid, intrinsics.fx * baseline / np.where(valid, disparity, 1.0), np.nan
    )


def depth_to_points(depth: np.ndarray, camera: Camera, stride: int = 1) -> np.ndarray:
    """Depth image to vehicle-frame points, skipping unknown pixels."""
    k = camera.intrinsics
    v, u = np.mgrid[0 : k.height : stride, 0 : k.width : stride]
    z = depth[::stride, ::stride]
    ok = np.isfinite(z)
    xy = k.undistort(np.stack([(u[ok] - k.cx) / k.fx, (v[ok] - k.cy) / k.fy], axis=-1))
    cam = np.column_stack([xy * z[ok][:, None], z[ok]])
    return camera.to_vehicle(cam)


@dataclass(frozen=True)
class FlowResult:
    points: np.ndarray
    moved: np.ndarray
    valid: np.ndarray

    @property
    def flow(self) -> np.ndarray:
        return self.moved - self.points


def lucas_kanade(
    first: np.ndarray,
    second: np.ndarray,
    points: np.ndarray,
    window: int = 7,
    levels: int = 3,
    iterations: int = 12,
    max_residual: float = 0.08,
) -> FlowResult:
    """Track points from one frame to the next with pyramidal Lucas-Kanade."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    pyr_a = pyramid(to_gray(first), levels)
    pyr_b = pyramid(to_gray(second), levels)
    offsets = np.arange(-window, window + 1)
    du, dv = np.meshgrid(offsets, offsets)
    du, dv = du.ravel(), dv.ravel()
    weight = np.exp(-(du**2 + dv**2) / (2 * (window / 2) ** 2))
    flow = np.zeros_like(points)
    valid = np.ones(len(points), dtype=bool)
    residual = np.zeros(len(points))
    for level in range(len(pyr_a) - 1, -1, -1):
        a, b = pyr_a[level], pyr_b[level]
        gx, gy = sobel(a)
        base = points / 2**level
        u = base[:, :1] + du
        v = base[:, 1:] + dv
        ta = bilinear_sample(a, u, v, np.nan)
        ix = np.nan_to_num(bilinear_sample(gx, u, v))
        iy = np.nan_to_num(bilinear_sample(gy, u, v))
        hxx = (weight * ix * ix).sum(axis=1)
        hxy = (weight * ix * iy).sum(axis=1)
        hyy = (weight * iy * iy).sum(axis=1)
        det = hxx * hyy - hxy**2
        smallest = (hxx + hyy) / 2 - np.sqrt(((hxx - hyy) / 2) ** 2 + hxy**2)
        usable = smallest > 1e-4
        if level == 0:
            valid &= usable
        safe = np.where(usable, det, 1.0)
        flow *= 2
        for _ in range(iterations):
            tb = bilinear_sample(b, u + flow[:, :1], v + flow[:, 1:], np.nan)
            diff = np.nan_to_num(ta - tb)
            ex = (weight * ix * diff).sum(axis=1)
            ey = (weight * iy * diff).sum(axis=1)
            step_u = np.where(usable, (hyy * ex - hxy * ey) / safe, 0.0)
            step_v = np.where(usable, (hxx * ey - hxy * ex) / safe, 0.0)
            step = np.stack([step_u, step_v], axis=-1)
            flow += np.clip(step, -window, window)
            if np.abs(step).max(initial=0.0) < 0.01:
                break
        if level == 0:
            tb = bilinear_sample(b, u + flow[:, :1], v + flow[:, 1:], np.nan)
            valid &= np.isfinite(tb).all(axis=1)
            residual = np.abs(np.nan_to_num(ta - tb)).mean(axis=1)
    valid &= residual < max_residual
    return FlowResult(points, points + flow, valid)


def focus_of_expansion(flow: FlowResult, iterations: int = 100) -> np.ndarray | None:
    """The pixel the car is heading for: where all flow lines meet (RANSAC)."""
    ok = flow.valid & (np.linalg.norm(flow.flow, axis=1) > 0.3)
    p, d = flow.points[ok], flow.flow[ok]
    if len(p) < 4:
        return None
    normal = np.column_stack([-d[:, 1], d[:, 0]])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    offset = (normal * p).sum(axis=1)
    rng = np.random.default_rng(0)
    best = np.zeros(len(p), dtype=bool)
    for _ in range(iterations):
        i, j = rng.choice(len(p), 2, replace=False)
        a = normal[[i, j]]
        if abs(np.linalg.det(a)) < 1e-3:
            continue
        guess = np.linalg.solve(a, offset[[i, j]])
        inliers = np.abs(normal @ guess - offset) < 3.0
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < 4:
        return None
    return np.linalg.lstsq(normal[best], offset[best], rcond=None)[0]


def time_to_contact(flow: FlowResult, foe: np.ndarray, dt: float) -> np.ndarray:
    """Seconds until each tracked point reaches the camera plane.

    Needs neither speed nor distance, only how fast things grow. NaN for
    points that are not approaching.
    """
    radial = flow.points - foe
    distance = np.linalg.norm(radial, axis=1)
    growth = (flow.flow * radial).sum(axis=1) / np.maximum(distance, 1e-6)
    ok = flow.valid & (growth > 1e-3) & (distance > 2)
    return np.where(ok, distance / np.where(ok, growth, 1.0) * dt, np.nan)


def smooth_disparity(disparity: np.ndarray, radius: int = 2) -> np.ndarray:
    """Fill small holes with the mean of the valid neighbours."""
    known = np.isfinite(disparity)
    total = box_filter(np.where(known, disparity, 0.0), radius)
    share = box_filter(known.astype(float), radius)
    enough = share > 0.4
    filled = np.where(enough, total / np.where(enough, share, 1.0), math.nan)
    return np.where(known, disparity, filled)
