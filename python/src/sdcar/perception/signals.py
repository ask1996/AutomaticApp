"""Traffic light state and traffic sign shape from colour and geometry."""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from .filters import Region, closing, connected_components, opening, rgb_to_hsv

# Hue ranges in degrees. Red wraps around zero.
LAMP_HUES = {
    "red": ((345.0, 360.0), (0.0, 15.0)),
    "yellow": ((35.0, 65.0),),
    "green": ((100.0, 170.0),),
}


def hue_mask(
    hsv: np.ndarray,
    ranges: tuple[tuple[float, float], ...],
    min_saturation: float,
    min_value: float,
) -> np.ndarray:
    hue = hsv[..., 0]
    hit = np.zeros(hue.shape, dtype=bool)
    for low, high in ranges:
        hit |= (hue >= low) & (hue <= high)
    return hit & (hsv[..., 1] >= min_saturation) & (hsv[..., 2] >= min_value)


@dataclass(frozen=True)
class LightDetection:
    state: str
    center: tuple[float, float]
    radius: float
    score: float


def _dark_surround(value: np.ndarray, region: Region) -> float:
    """How dark the ring around a lamp is, 0..1. Lamps sit in black housings."""
    u, v = region.centroid
    r = max(region.width, region.height) / 2
    r0, r1 = max(int(v - 3 * r), 0), min(int(v + 3 * r) + 2, value.shape[0])
    c0, c1 = max(int(u - 2 * r), 0), min(int(u + 2 * r) + 2, value.shape[1])
    vv, uu = np.mgrid[r0:r1, c0:c1]
    distance = np.hypot(uu - u, vv - v)
    ring = (distance > 1.15 * r + 0.8) & (np.abs(uu - u) < 1.1 * r)
    if not ring.any():
        return 0.0
    return float((value[r0:r1, c0:c1][ring] < 0.35).mean())


def detect_lights(
    image: np.ndarray, max_row: float | None = None, min_area: int = 4
) -> list[LightDetection]:
    """Lit traffic lamps above ``max_row`` (pass the horizon), best first."""
    limit = image.shape[0] if max_row is None else int(max(max_row, 0))
    top = image[:limit]
    if top.size == 0:
        return []
    hsv = rgb_to_hsv(top)
    out = []
    for state, ranges in LAMP_HUES.items():
        mask = closing(hue_mask(hsv, ranges, 0.55, 0.55), 1)
        for region in connected_components(mask)[1]:
            if region.area < min_area:
                continue
            aspect = region.width / region.height
            if not 0.5 < aspect < 2.0 or region.fill_ratio < 0.5:
                continue
            dark = _dark_surround(hsv[..., 2], region)
            if dark < 0.4:
                continue
            roundness = 1 - abs(region.fill_ratio - math.pi / 4)
            radius = math.sqrt(region.area / math.pi)
            out.append(LightDetection(state, region.centroid, radius, dark * roundness))
    return sorted(out, key=lambda d: -d.score)


@dataclass
class LightStateFilter:
    """Majority vote over recent frames, so one bad frame can't flip the state.

    Going to "red" needs fewer votes than leaving it: braking for a light
    that was green costs little, running a red one does not.
    """

    window: int = 7
    votes_to_stop: int = 2
    votes_to_go: int = 4
    state: str = "unknown"
    history: deque[str] = field(default_factory=deque)

    def update(self, detections: list[LightDetection]) -> str:
        self.history.append(detections[0].state if detections else "none")
        while len(self.history) > self.window:
            self.history.popleft()
        counts = Counter(self.history)
        recent = list(self.history)[-self.votes_to_stop :]
        for state in ("red", "yellow"):
            if len(recent) == self.votes_to_stop and set(recent) == {state}:
                self.state = state
                return state
        if counts["green"] >= self.votes_to_go and recent[-1] == "green":
            self.state = "green"
        elif counts["none"] == self.window:
            self.state = "unknown"
        return self.state


@dataclass(frozen=True)
class SignDetection:
    kind: str
    box: tuple[int, int, int, int]
    sides: int


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Convex hull by the monotone chain method, counter-clockwise."""
    pts = np.unique(np.asarray(points, dtype=float), axis=0)
    if len(pts) <= 2:
        return pts

    def half(sequence: np.ndarray) -> list[np.ndarray]:
        chain: list[np.ndarray] = []
        for p in sequence:
            while len(chain) >= 2:
                a, b = chain[-2], chain[-1]
                if (b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0]):
                    break
                chain.pop()
            chain.append(p)
        return chain[:-1]

    return np.array(half(pts) + half(pts[::-1]))


def simplify_polygon(polygon: np.ndarray, tolerance: float) -> np.ndarray:
    """Drop vertices that lie closer than ``tolerance`` to the outline."""
    points = [np.asarray(p) for p in polygon]
    while len(points) > 3:
        errors = []
        for i, p in enumerate(points):
            a, b = points[i - 1], points[(i + 1) % len(points)]
            chord = b - a
            length = math.hypot(*chord)
            cross = chord[0] * (p[1] - a[1]) - chord[1] * (p[0] - a[0])
            errors.append(abs(cross) / max(length, 1e-9))
        worst = int(np.argmin(errors))
        if errors[worst] > tolerance:
            break
        points.pop(worst)
    return np.array(points)


def polygon_area(polygon: np.ndarray) -> float:
    nxt = np.roll(polygon, -1, axis=0)
    cross = polygon[:, 0] * nxt[:, 1] - nxt[:, 0] * polygon[:, 1]
    return float(abs(cross.sum()) / 2)


def classify_outline(points: np.ndarray) -> tuple[str, int]:
    """Name a sign from its outline: triangle, square, octagon or circle."""
    hull = convex_hull(points)
    if len(hull) < 3:
        return "unknown", len(hull)
    size = float(np.ptp(hull, axis=0).max())
    corners = simplify_polygon(hull, 0.035 * size + 0.3)
    n = len(corners)
    if n == 3:
        return "triangle", 3
    if n == 4:
        return "square", 4
    area = polygon_area(hull)
    center = hull.mean(axis=0)
    radii = np.linalg.norm(corners - center, axis=1)
    # A regular octagon fills 90% of the circle through its corners.
    fill = area / (math.pi * radii.max() ** 2)
    if n <= 8 and fill < 0.94:
        return "octagon", n
    return "circle", n


def detect_signs(image: np.ndarray, min_area: int = 60) -> list[SignDetection]:
    """Red-bordered signs: stop, yield/warning and speed limit shapes."""
    hsv = rgb_to_hsv(image)
    red = opening(hue_mask(hsv, LAMP_HUES["red"], 0.5, 0.25), 1)
    labels, regions = connected_components(red)
    names = {"octagon": "stop", "triangle": "warning", "circle": "limit"}
    out = []
    for region in regions:
        if region.area < min_area or not 0.6 < region.width / region.height < 1.6:
            continue
        rows, cols = np.nonzero(labels == region.label)
        shape, sides = classify_outline(np.column_stack([cols, rows]))
        if shape not in names:
            continue
        kind = names[shape]
        if shape == "triangle":
            # Yield signs point down: their mass is in the upper half.
            middle = (region.box[1] + region.box[3]) / 2
            kind = "yield" if region.centroid[1] < middle else "warning"
        out.append(SignDetection(kind, region.box, sides))
    return out
