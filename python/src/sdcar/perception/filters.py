"""Image filters written with plain NumPy.

OpenCV has faster versions of all of these. They are written out here so
the package installs with nothing but NumPy and so each step of the lane
and object detectors can be read and tested.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """Luminance of an RGB image (Rec. 601 weights)."""
    if image.ndim == 2:
        return image
    return image @ np.array([0.299, 0.587, 0.114])


def rgb_to_hsv(image: np.ndarray) -> np.ndarray:
    """RGB in 0..1 to hue in degrees, saturation and value in 0..1."""
    r, g, b = image[..., 0], image[..., 1], image[..., 2]
    high = image.max(axis=-1)
    span = high - image.min(axis=-1)
    safe = np.where(span > 0, span, 1.0)
    hue = np.where(
        high == r,
        np.mod((g - b) / safe, 6.0),
        np.where(high == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0),
    )
    hue = np.where(span > 0, hue * 60.0, 0.0)
    sat = np.where(high > 0, span / np.where(high > 0, high, 1.0), 0.0)
    return np.stack([hue, sat, high], axis=-1)


def convolve_axis(image: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Correlate with a 1-D kernel along one axis, repeating the edges."""
    if len(kernel) % 2 == 0:
        raise ValueError("kernel length must be odd")
    r = len(kernel) // 2
    pad = [(0, 0)] * image.ndim
    pad[axis] = (r, r)
    padded = np.pad(image, pad, mode="edge")
    n = image.shape[axis]
    out = np.zeros(image.shape, dtype=float)
    index: list[slice] = [slice(None)] * image.ndim
    for i, weight in enumerate(kernel):
        if weight == 0:
            continue
        index[axis] = slice(i, i + n)
        out += weight * padded[tuple(index)]
    return out


def gaussian_kernel(sigma: float) -> np.ndarray:
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    r = max(1, math.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    kernel = gaussian_kernel(sigma)
    return convolve_axis(convolve_axis(image, kernel, 0), kernel, 1)


def sobel(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical derivative, scaled to per-pixel slope."""
    smooth = np.array([0.25, 0.5, 0.25])
    diff = np.array([-0.5, 0.0, 0.5])
    gx = convolve_axis(convolve_axis(image, smooth, 0), diff, 1)
    gy = convolve_axis(convolve_axis(image, smooth, 1), diff, 0)
    return gx, gy


def integral_image(image: np.ndarray) -> np.ndarray:
    """Summed-area table with a leading row and column of zeros."""
    out = np.zeros((image.shape[0] + 1, image.shape[1] + 1))
    out[1:, 1:] = image.cumsum(axis=0).cumsum(axis=1)
    return out


def box_filter(image: np.ndarray, radius: int) -> np.ndarray:
    """Mean over a square window; windows are cut off at the border."""
    table = integral_image(image)
    h, w = image.shape
    r0 = np.clip(np.arange(h) - radius, 0, h)
    r1 = np.clip(np.arange(h) + radius + 1, 0, h)
    c0 = np.clip(np.arange(w) - radius, 0, w)
    c1 = np.clip(np.arange(w) + radius + 1, 0, w)
    total = (
        table[np.ix_(r1, c1)]
        - table[np.ix_(r0, c1)]
        - table[np.ix_(r1, c0)]
        + table[np.ix_(r0, c0)]
    )
    return total / np.outer(r1 - r0, c1 - c0)


def otsu_threshold(image: np.ndarray, bins: int = 128) -> float:
    """Threshold that best splits the histogram into two groups."""
    hist, edges = np.histogram(image, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    weight = hist.cumsum()
    mean = (hist * centers).cumsum()
    total, total_mean = weight[-1], mean[-1]
    rest = total - weight
    valid = (weight > 0) & (rest > 0)
    if not valid.any():
        return float(centers[0])
    between = np.zeros(bins)
    m0 = mean[valid] / weight[valid]
    m1 = (total_mean - mean[valid]) / rest[valid]
    between[valid] = weight[valid] * rest[valid] * (m0 - m1) ** 2
    # A clean gap between the groups gives a flat maximum; use its middle.
    best = np.flatnonzero(between >= between.max() * (1 - 1e-12))
    return float(edges[1:][best].mean())


def dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    return box_filter(mask.astype(float), radius) > 1e-9


def erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    return box_filter(mask.astype(float), radius) > 1 - 1e-9


def opening(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Remove specks smaller than the window."""
    return dilate(erode(mask, radius), radius)


def closing(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Fill holes smaller than the window."""
    return erode(dilate(mask, radius), radius)


def non_max_suppression_edges(
    magnitude: np.ndarray, gx: np.ndarray, gy: np.ndarray
) -> np.ndarray:
    """Keep only pixels that peak across the edge, thinning it to one pixel."""
    padded = np.pad(magnitude, 1)
    angle = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)
    sector = np.round(angle / 45.0).astype(int) % 4
    offsets = [(0, 1), (1, 1), (1, 0), (1, -1)]
    h, w = magnitude.shape
    keep = np.zeros_like(magnitude, dtype=bool)
    for s, (dr, dc) in enumerate(offsets):
        ahead = padded[1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w]
        behind = padded[1 - dr : 1 - dr + h, 1 - dc : 1 - dc + w]
        peak = (magnitude >= ahead) & (magnitude > behind)
        keep |= (sector == s) & peak
    return np.where(keep, magnitude, 0.0)


def canny(
    image: np.ndarray, low: float = 0.03, high: float = 0.09, sigma: float = 1.0
) -> np.ndarray:
    """Canny edges: weak edges survive only when joined to a strong one."""
    if not 0 <= low <= high:
        raise ValueError("need 0 <= low <= high")
    gx, gy = sobel(gaussian_blur(to_gray(image), sigma))
    thin = non_max_suppression_edges(np.hypot(gx, gy), gx, gy)
    strong = thin >= high
    weak = thin >= low
    out = strong.copy()
    queue = deque(zip(*np.nonzero(strong), strict=True))
    h, w = out.shape
    while queue:
        r, c = queue.popleft()
        for rr in range(max(r - 1, 0), min(r + 2, h)):
            for cc in range(max(c - 1, 0), min(c + 2, w)):
                if weak[rr, cc] and not out[rr, cc]:
                    out[rr, cc] = True
                    queue.append((rr, cc))
    return out


@dataclass(frozen=True)
class Region:
    """A connected group of pixels. The box is (left, top, right, bottom)."""

    label: int
    area: int
    box: tuple[int, int, int, int]
    centroid: tuple[float, float]  # (u, v)

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> int:
        return self.box[3] - self.box[1]

    @property
    def fill_ratio(self) -> float:
        return self.area / (self.width * self.height)


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, list[Region]]:
    """8-connected labelling by merging horizontal runs with union-find."""
    parent: list[int] = []

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    runs: list[tuple[int, int, int]] = []  # row, start, end (exclusive)
    previous: list[int] = []
    for r in range(mask.shape[0]):
        row = np.concatenate([[0], mask[r].astype(np.int8), [0]])
        change = np.flatnonzero(np.diff(row))
        current = []
        for start, end in zip(change[::2], change[1::2], strict=True):
            index = len(runs)
            runs.append((r, int(start), int(end)))
            parent.append(index)
            current.append(index)
            for j in previous:
                if runs[j][1] <= end and runs[j][2] >= start:
                    a, b = find(index), find(j)
                    parent[max(a, b)] = min(a, b)
        previous = current

    labels = np.zeros(mask.shape, dtype=int)
    groups: dict[int, list[tuple[int, int, int]]] = {}
    for i, run in enumerate(runs):
        groups.setdefault(find(i), []).append(run)
    regions = []
    for label, members in enumerate(groups.values(), start=1):
        area = 0
        sum_u = sum_v = 0.0
        for r, start, end in members:
            labels[r, start:end] = label
            n = end - start
            area += n
            sum_u += n * (start + end - 1) / 2
            sum_v += n * r
        box = (
            min(m[1] for m in members),
            min(m[0] for m in members),
            max(m[2] for m in members),
            max(m[0] for m in members) + 1,
        )
        regions.append(Region(label, area, box, (sum_u / area, sum_v / area)))
    return labels, regions


@dataclass(frozen=True)
class HoughLine:
    """A line ``u cos(theta) + v sin(theta) = rho`` and its vote count."""

    rho: float
    theta: float
    votes: int

    def u_at(self, v: float) -> float:
        c = math.cos(self.theta)
        if abs(c) < 1e-9:
            return math.nan
        return (self.rho - v * math.sin(self.theta)) / c


def hough_lines(
    edges: np.ndarray,
    max_lines: int = 8,
    min_votes: int = 25,
    theta_range: tuple[float, float] = (-90.0, 90.0),
    theta_step: float = 1.0,
) -> list[HoughLine]:
    """Strongest straight lines among the edge pixels, best first."""
    v, u = np.nonzero(edges)
    if len(u) == 0:
        return []
    thetas = np.radians(np.arange(theta_range[0], theta_range[1], theta_step))
    limit = math.ceil(math.hypot(*edges.shape))
    rho = u[:, None] * np.cos(thetas) + v[:, None] * np.sin(thetas)
    bins = np.round(rho).astype(int) + limit
    votes = np.zeros((2 * limit + 1, len(thetas)), dtype=int)
    for t in range(len(thetas)):
        votes[:, t] = np.bincount(bins[:, t], minlength=2 * limit + 1)
    lines = []
    for _ in range(max_lines):
        r, t = np.unravel_index(votes.argmax(), votes.shape)
        count = int(votes[r, t])
        if count < min_votes:
            break
        lines.append(HoughLine(float(r - limit), float(thetas[t]), count))
        # Blank the neighbourhood so one thick line isn't reported many times.
        votes[max(r - 8, 0) : r + 9, max(t - 6, 0) : t + 7] = 0
    return lines


def harris_corners(
    image: np.ndarray,
    max_corners: int = 200,
    quality: float = 0.01,
    min_distance: int = 6,
    sigma: float = 1.5,
) -> np.ndarray:
    """Corner positions (u, v), strongest first, at least ``min_distance`` apart."""
    gray = to_gray(image)
    gx, gy = sobel(gray)
    a = gaussian_blur(gx * gx, sigma)
    b = gaussian_blur(gx * gy, sigma)
    c = gaussian_blur(gy * gy, sigma)
    # Smaller eigenvalue of the structure tensor (Shi and Tomasi's score).
    score = (a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b * b)
    border = min_distance
    score[:border] = score[-border:] = 0
    score[:, :border] = score[:, -border:] = 0
    best = score.max()
    if best <= 0:
        return np.zeros((0, 2))
    v, u = np.nonzero(score > quality * best)
    order = np.argsort(-score[v, u], kind="stable")
    taken = np.zeros(score.shape, dtype=bool)
    out = []
    for i in order:
        if taken[v[i], u[i]]:
            continue
        out.append((float(u[i]), float(v[i])))
        if len(out) >= max_corners:
            break
        taken[
            max(v[i] - min_distance, 0) : v[i] + min_distance + 1,
            max(u[i] - min_distance, 0) : u[i] + min_distance + 1,
        ] = True
    return np.array(out).reshape(-1, 2)


def pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    """The image followed by half-size copies, blurred before each halving."""
    out = [image]
    for _ in range(levels - 1):
        if min(out[-1].shape[:2]) < 16:
            break
        out.append(gaussian_blur(out[-1], 1.0)[::2, ::2])
    return out


def local_contrast(image: np.ndarray, radius: int = 12) -> np.ndarray:
    """Subtract the local mean and divide by the local spread.

    Makes one threshold work across a frame lit by headlights near the car
    and almost black farther away.
    """
    mean = box_filter(image, radius)
    var = box_filter(image * image, radius) - mean**2
    return (image - mean) / np.sqrt(np.maximum(var, 0) + 1e-4)
