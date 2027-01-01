"""Pinhole camera with lens distortion, plus the ground-plane maths.

Two frames are used throughout the package:

* vehicle: x forward, y left, z up, origin on the road under the rear axle
* camera: x right, y down, z along the optical axis

Everything that turns pixels into metres on the road relies on the road
being flat. On a hill the distances drift, and that is a limit of a single
camera rather than of this code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Rotation that takes vehicle axes to camera axes when the camera looks
# straight ahead: right = -left, down = -up, forward = forward.
_VEHICLE_TO_CAMERA = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def rotation_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Rotation matrix for yaw, then pitch, then roll (radians, z-y-x order)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


@dataclass(frozen=True)
class Intrinsics:
    """Focal lengths and principal point in pixels, and Brown distortion."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0

    def __post_init__(self) -> None:
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("focal lengths must be positive")
        if self.width < 1 or self.height < 1:
            raise ValueError("image size must be positive")

    @classmethod
    def from_fov(cls, width: int, height: int, fov_deg: float) -> Intrinsics:
        """Square pixels, centred principal point, horizontal field of view."""
        if not 0 < fov_deg < 180:
            raise ValueError("field of view must be between 0 and 180 degrees")
        f = width / (2 * math.tan(math.radians(fov_deg) / 2))
        return cls(f, f, (width - 1) / 2, (height - 1) / 2, width, height)

    @property
    def matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]]
        )

    @property
    def distorted(self) -> bool:
        return any((self.k1, self.k2, self.p1, self.p2))

    def distort(self, xy: np.ndarray) -> np.ndarray:
        """Apply lens distortion to normalised image coordinates."""
        if not self.distorted:
            return xy
        x, y = xy[..., 0], xy[..., 1]
        r2 = x * x + y * y
        radial = 1 + r2 * (self.k1 + r2 * self.k2)
        xd = x * radial + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)
        yd = y * radial + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y
        return np.stack([xd, yd], axis=-1)

    def undistort(self, xy: np.ndarray, iterations: int = 12) -> np.ndarray:
        """Invert :meth:`distort` by fixed-point iteration.

        There is no closed form. The iteration converges for the mild
        distortion of ordinary lenses, not for fisheye ones.
        """
        if not self.distorted:
            return xy
        guess = np.array(xy, dtype=float)
        for _ in range(iterations):
            guess = guess + (xy - self.distort(guess))
        return guess


@dataclass
class Camera:
    """A camera bolted to the car.

    ``position`` is in the vehicle frame. ``pitch`` is positive when the
    camera looks down, which is how dash cameras are usually mounted.
    """

    intrinsics: Intrinsics
    position: tuple[float, float, float] = (1.5, 0.0, 1.4)
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    rotation: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        body = rotation_from_euler(self.roll, self.pitch, self.yaw)
        self.rotation = _VEHICLE_TO_CAMERA @ body.T

    @property
    def center(self) -> np.ndarray:
        return np.asarray(self.position, dtype=float)

    def to_camera(self, points: np.ndarray) -> np.ndarray:
        """Vehicle-frame points (..., 3) in the camera frame."""
        return (np.asarray(points, dtype=float) - self.center) @ self.rotation.T

    def to_vehicle(self, points: np.ndarray) -> np.ndarray:
        """Camera-frame points (..., 3) in the vehicle frame."""
        return np.asarray(points, dtype=float) @ self.rotation + self.center

    def project(
        self, points: np.ndarray, near: float = 0.1
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project vehicle-frame points.

        Returns pixel coordinates (..., 2) and depth. Points closer than
        ``near``, or behind the camera, get NaN pixels.
        """
        cam = self.to_camera(points)
        depth = cam[..., 2]
        ok = depth > near
        safe = np.where(ok, depth, 1.0)
        xy = self.intrinsics.distort(cam[..., :2] / safe[..., None])
        k = self.intrinsics
        uv = np.stack([k.fx * xy[..., 0] + k.cx, k.fy * xy[..., 1] + k.cy], axis=-1)
        uv[~ok] = np.nan
        return uv, depth

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """Unit viewing directions in the vehicle frame for pixels (..., 2)."""
        k = self.intrinsics
        px = np.asarray(pixels, dtype=float)
        xy = np.stack([(px[..., 0] - k.cx) / k.fx, (px[..., 1] - k.cy) / k.fy], axis=-1)
        xy = k.undistort(xy)
        direction = np.concatenate([xy, np.ones_like(xy[..., :1])], axis=-1)
        direction = direction @ self.rotation
        return direction / np.linalg.norm(direction, axis=-1, keepdims=True)

    def pixel_to_ground(self, pixels: np.ndarray) -> np.ndarray:
        """Where each pixel's ray meets the road (z = 0), as (x, y) metres.

        Pixels at or above the horizon never meet it and give NaN.
        """
        d = self.rays(pixels)
        down = d[..., 2]
        hits = down < -1e-6
        t = np.where(hits, -self.center[2] / np.where(hits, down, -1.0), np.nan)
        return self.center[:2] + d[..., :2] * t[..., None]

    def horizon_row(self) -> float:
        """Image row of the horizon along the centre column."""
        return self.intrinsics.cy - self.intrinsics.fy * math.tan(self.pitch)

    def ground_homography(self) -> np.ndarray:
        """3x3 matrix taking road points (x, y, 1) to pixels, ignoring distortion."""
        rt = np.column_stack(
            [self.rotation[:, 0], self.rotation[:, 1], -self.rotation @ self.center]
        )
        h = self.intrinsics.matrix @ rt
        return h / np.linalg.norm(h)

    def distance_from_height(self, pixel_height: float, real_height: float) -> float:
        """Range to an object of known height from how tall it looks."""
        if pixel_height <= 0:
            raise ValueError("pixel height must be positive")
        return self.intrinsics.fy * real_height / pixel_height


def bilinear_sample(
    image: np.ndarray, u: np.ndarray, v: np.ndarray, fill: float = 0.0
) -> np.ndarray:
    """Sample ``image`` at float positions; outside the image gives ``fill``."""
    h, w = image.shape[:2]
    inside = (u >= 0) & (v >= 0) & (u <= w - 1) & (v <= h - 1)
    inside &= np.isfinite(u) & np.isfinite(v)
    uu = np.where(inside, u, 0.0)
    vv = np.where(inside, v, 0.0)
    u0 = np.minimum(uu.astype(int), max(w - 2, 0))
    v0 = np.minimum(vv.astype(int), max(h - 2, 0))
    u1 = np.minimum(u0 + 1, w - 1)
    v1 = np.minimum(v0 + 1, h - 1)
    fu, fv = uu - u0, vv - v0
    if image.ndim == 3:
        fu, fv = fu[..., None], fv[..., None]
        inside = inside[..., None]
    top = image[v0, u0] * (1 - fu) + image[v0, u1] * fu
    bottom = image[v1, u0] * (1 - fu) + image[v1, u1] * fu
    return np.where(inside, top * (1 - fv) + bottom * fv, fill)


@dataclass(frozen=True)
class BirdsEyeView:
    """A top-down grid over the road in front of the car.

    Row 0 is the far edge and column 0 the left edge, so the picture reads
    the way a driver would draw it.
    """

    x_min: float = 4.0
    x_max: float = 44.0
    y_min: float = -8.0
    y_max: float = 8.0
    resolution: float = 0.1

    def __post_init__(self) -> None:
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("bird's-eye view limits are empty")
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")

    @property
    def shape(self) -> tuple[int, int]:
        rows = round((self.x_max - self.x_min) / self.resolution)
        cols = round((self.y_max - self.y_min) / self.resolution)
        return rows, cols

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """Road x and y of every cell, both shaped like the grid."""
        rows, cols = self.shape
        x = self.x_max - (np.arange(rows) + 0.5) * self.resolution
        y = self.y_max - (np.arange(cols) + 0.5) * self.resolution
        return np.meshgrid(x, y, indexing="ij")

    def to_cells(self, xy: np.ndarray) -> np.ndarray:
        """Road (x, y) to fractional (row, col)."""
        xy = np.asarray(xy, dtype=float)
        row = (self.x_max - xy[..., 0]) / self.resolution - 0.5
        col = (self.y_max - xy[..., 1]) / self.resolution - 0.5
        return np.stack([row, col], axis=-1)

    def to_road(self, cells: np.ndarray) -> np.ndarray:
        """Fractional (row, col) to road (x, y)."""
        cells = np.asarray(cells, dtype=float)
        x = self.x_max - (cells[..., 0] + 0.5) * self.resolution
        y = self.y_max - (cells[..., 1] + 0.5) * self.resolution
        return np.stack([x, y], axis=-1)

    def warp(self, image: np.ndarray, camera: Camera) -> np.ndarray:
        """Resample a camera image onto the grid."""
        x, y = self.cell_centers()
        ground = np.stack([x, y, np.zeros_like(x)], axis=-1)
        uv, _ = camera.project(ground)
        return bilinear_sample(image, uv[..., 0], uv[..., 1])


def undistort_image(image: np.ndarray, intrinsics: Intrinsics) -> np.ndarray:
    """Resample an image so that straight lines in the world look straight."""
    k = intrinsics
    v, u = np.mgrid[0 : k.height, 0 : k.width].astype(float)
    xy = np.stack([(u - k.cx) / k.fx, (v - k.cy) / k.fy], axis=-1)
    source = k.distort(xy)
    return bilinear_sample(
        image, source[..., 0] * k.fx + k.cx, source[..., 1] * k.fy + k.cy
    )


def estimate_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Homography from four or more point pairs (normalised DLT)."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.shape != dst.shape or len(src) < 4:
        raise ValueError("need at least four matching point pairs")

    def normaliser(points: np.ndarray) -> np.ndarray:
        mean = points.mean(axis=0)
        spread = np.linalg.norm(points - mean, axis=1).mean()
        s = math.sqrt(2) / max(spread, 1e-12)
        return np.array([[s, 0, -s * mean[0]], [0, s, -s * mean[1]], [0, 0, 1]])

    ts, td = normaliser(src), normaliser(dst)
    ones = np.ones((len(src), 1))
    ps = np.hstack([src, ones]) @ ts.T
    pd = np.hstack([dst, ones]) @ td.T
    zero = np.zeros_like(ps)
    a = np.vstack(
        [
            np.hstack([ps, zero, -pd[:, :1] * ps]),
            np.hstack([zero, ps, -pd[:, 1:2] * ps]),
        ]
    )
    h = np.linalg.svd(a)[2][-1].reshape(3, 3)
    h = np.linalg.inv(td) @ h @ ts
    return h / np.linalg.norm(h) * np.sign(h[2, 2] or 1.0)


def apply_homography(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    out = np.concatenate([points, np.ones_like(points[..., :1])], axis=-1) @ h.T
    return out[..., :2] / out[..., 2:]
