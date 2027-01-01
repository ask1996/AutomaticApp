"""Lane detection: paint mask, line search, polynomial fit and tracking.

The camera image is warped to a top-down view first. Lane lines that
converge in the picture become parallel there, so a line can be described
by one cubic in metres and both sides must be a lane width apart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .camera import BirdsEyeView, Camera
from .filters import box_filter, closing, to_gray


@dataclass(frozen=True)
class LanePolynomial:
    """``y = c0 + c1 x + c2 x^2 + c3 x^3`` in road metres."""

    coeffs: tuple[float, ...]
    x_min: float
    x_max: float
    inliers: int = 0
    residual: float = 0.0

    def __call__(self, x: np.ndarray | float) -> np.ndarray:
        return np.polynomial.polynomial.polyval(x, self.coeffs)

    def slope(self, x: float) -> float:
        return float(sum(i * c * x ** (i - 1) for i, c in enumerate(self.coeffs) if i))

    def curvature(self, x: float) -> float:
        second = sum(
            i * (i - 1) * c * x ** (i - 2) for i, c in enumerate(self.coeffs) if i > 1
        )
        return float(second / (1 + self.slope(x) ** 2) ** 1.5)


@dataclass(frozen=True)
class LaneEstimate:
    """The ego lane. Positive ``offset`` means the lane centre is to the left."""

    left: LanePolynomial | None
    right: LanePolynomial | None
    offset: float
    heading: float
    curvature: float
    width: float
    confidence: float

    def center(self, x: float) -> float:
        return self.offset + self.heading * x + self.curvature * x**2 / 2


def paint_mask(
    bev: np.ndarray, line_width: float, resolution: float, min_contrast: float = 0.08
) -> np.ndarray:
    """Pixels brighter than the road on both sides a line width away.

    A plain brightness threshold also fires on a white truck or sunlit
    asphalt. Comparing with both neighbours only fires on thin stripes.
    """
    gray = to_gray(bev)
    reach = max(1, round(1.6 * line_width / resolution))
    left = np.zeros_like(gray)
    right = np.zeros_like(gray)
    left[:, reach:] = gray[:, :-reach]
    right[:, :-reach] = gray[:, reach:]
    # Cells the camera can't see are zero, so require both sides to be seen.
    seen = (left > 0) & (right > 0) & (gray > 0)
    contrast = np.minimum(gray - left, gray - right)
    local = np.maximum(box_filter(gray, reach * 4), 0.05)
    return seen & (contrast > min_contrast * np.minimum(1.0, local / 0.35))


def fit_polynomial_ransac(
    x: np.ndarray,
    y: np.ndarray,
    degree: int = 2,
    threshold: float = 0.12,
    iterations: int = 80,
    rng: np.random.Generator | None = None,
) -> LanePolynomial | None:
    """Polynomial through most of the points, ignoring outliers."""
    n = degree + 1
    if len(x) < n + 2:
        return None
    rng = rng or np.random.default_rng(0)
    span = x.max() - x.min()
    if span < 2.0:
        return None
    # Scale x to about 1, otherwise the cubic column swamps the others.
    scale = max(abs(x).max(), 1.0)
    design = np.vander(x / scale, n, increasing=True)
    best: np.ndarray | None = None
    best_count = 0
    for _ in range(iterations):
        pick = rng.choice(len(x), n, replace=False)
        if np.ptp(x[pick]) < 0.3 * span:
            continue
        try:
            coeffs = np.linalg.solve(design[pick], y[pick])
        except np.linalg.LinAlgError:
            continue
        inliers = np.abs(design @ coeffs - y) < threshold
        count = int(inliers.sum())
        if count > best_count:
            best, best_count = inliers, count
    if best is None or best_count < n + 2:
        return None
    ridge = np.diag([0.0] + [1e-3 * best_count] * degree)
    a = design[best]
    coeffs = np.linalg.solve(a.T @ a + ridge, a.T @ y[best])
    residual = float(np.sqrt(np.mean((a @ coeffs - y[best]) ** 2)))
    unscaled = tuple(float(c / scale**i) for i, c in enumerate(coeffs))
    return LanePolynomial(
        unscaled, float(x[best].min()), float(x[best].max()), best_count, residual
    )


@dataclass
class LaneDetector:
    """Finds the two lines of the lane the car is in, one frame at a time."""

    camera: Camera
    view: BirdsEyeView = field(default_factory=BirdsEyeView)
    line_width: float = 0.15
    window_half_width: float = 0.6
    window_count: int = 12
    min_pixels: int = 6
    expected_width: float = 3.6
    seed: int = 0

    def detect(
        self, image: np.ndarray, prior: LaneEstimate | None = None
    ) -> LaneEstimate | None:
        """Detect the ego lane; ``prior`` narrows the search when tracking."""
        bev = self.view.warp(image, self.camera)
        mask = closing(paint_mask(bev, self.line_width, self.view.resolution), 1)
        if prior is not None:
            found = self._from_mask(mask, prior)
            if found is not None and found.confidence > 0.5:
                return found
        return self._from_mask(mask, None)

    def _from_mask(
        self, mask: np.ndarray, prior: LaneEstimate | None
    ) -> LaneEstimate | None:
        rows, cols = np.nonzero(mask)
        if len(rows) == 0:
            return None
        road = self.view.to_road(np.stack([rows, cols], axis=-1))
        if prior is None:
            starts = self._find_bases(road)
            left = self._climb(road, starts[0])
            right = self._climb(road, starts[1])
        else:
            left = self._near_prior(road, prior, +0.5)
            right = self._near_prior(road, prior, -0.5)
        return self._combine(left, right)

    def _find_bases(self, road: np.ndarray) -> tuple[float | None, float | None]:
        """Lateral positions of the lines nearest the car on either side."""
        near = road[road[:, 0] < self.view.x_min + 12.0]
        res = self.view.resolution
        edges = np.arange(self.view.y_min, self.view.y_max + res, res)
        hist = np.histogram(near[:, 1], bins=edges)[0].astype(float)
        hist = np.convolve(hist, np.ones(5) / 5, mode="same")
        centers = (edges[:-1] + edges[1:]) / 2
        best: tuple[float, float | None, float | None] = (0.0, None, None)
        peaks = [
            i
            for i in range(1, len(hist) - 1)
            if hist[i] >= 1.0 and hist[i] >= hist[i - 1] and hist[i] > hist[i + 1]
        ]
        # Score pairs: strong peaks, a plausible width, and near the car.
        for i in peaks:
            for j in peaks:
                gap = centers[j] - centers[i]
                if not 0.7 < gap / self.expected_width < 1.3:
                    continue
                middle = (centers[i] + centers[j]) / 2
                if abs(middle) > 0.75 * self.expected_width:
                    continue
                score = min(hist[i], 6) + min(hist[j], 6)
                score *= math.exp(-abs(gap - self.expected_width) / 0.5)
                score *= math.exp(-abs(middle) / 1.5)
                if score > best[0]:
                    best = (score, centers[j], centers[i])
        if best[1] is not None or not peaks:
            return best[1], best[2]
        # Only one line is visible: keep whichever side has it.
        y = min((centers[i] for i in peaks), key=abs)
        return (y, None) if y > 0 else (None, y)

    def _climb(self, road: np.ndarray, start: float | None) -> LanePolynomial | None:
        """Follow a line away from the car with a stack of windows."""
        if start is None:
            return None
        step = (self.view.x_max - self.view.x_min) / self.window_count
        center, drift = start, 0.0
        last_x: float | None = None
        kept = []
        for i in range(self.window_count):
            x0 = self.view.x_min + i * step
            guess = center + drift * step
            inside = (road[:, 0] >= x0) & (road[:, 0] < x0 + step)
            inside &= np.abs(road[:, 1] - guess) < self.window_half_width
            if inside.sum() >= self.min_pixels:
                points = road[inside]
                new = float(np.median(points[:, 1]))
                if last_x is not None:
                    slope = (new - center) / (x0 - last_x)
                    drift = 0.5 * drift + 0.5 * float(np.clip(slope, -0.25, 0.25))
                kept.append(points)
                center, last_x = new, x0
            else:
                center = guess
        if not kept:
            return None
        points = np.vstack(kept)
        return self._fit(points)

    def _near_prior(
        self, road: np.ndarray, prior: LaneEstimate, side: float
    ) -> LanePolynomial | None:
        x = road[:, 0]
        expected = prior.offset + prior.heading * x + prior.curvature * x**2 / 2
        expected = expected + side * prior.width
        near = np.abs(road[:, 1] - expected) < 0.7 * self.window_half_width
        return self._fit(road[near])

    def _fit(self, points: np.ndarray) -> LanePolynomial | None:
        rng = np.random.default_rng(self.seed)
        return fit_polynomial_ransac(points[:, 0], points[:, 1], rng=rng)

    def _combine(
        self, left: LanePolynomial | None, right: LanePolynomial | None
    ) -> LaneEstimate | None:
        if left is None and right is None:
            return None
        width = self.expected_width
        if left is not None and right is not None:
            probe = np.linspace(self.view.x_min, self.view.x_min + 15, 6)
            gap = left(probe) - right(probe)
            width = float(gap.mean())
            parallel = float(np.std(gap))
            if not 2.4 < width < 5.0 or parallel > 0.6:
                # They disagree; trust the one with more paint behind it.
                if left.inliers >= right.inliers:
                    right = None
                else:
                    left = None
                width = self.expected_width
        parts, weights = [], []
        for line, shift in ((left, -width / 2), (right, width / 2)):
            if line is not None:
                coeffs = np.array(line.coeffs[:3])
                coeffs[0] += shift
                parts.append(coeffs)
                weights.append(line.inliers * (line.x_max - line.x_min))
        mean = np.average(parts, axis=0, weights=weights)
        support = sum(
            min(1.0, line.inliers / 150)
            * min(1.0, (line.x_max - line.x_min) / 20)
            * math.exp(-line.residual / 0.1)
            for line in (left, right)
            if line is not None
        )
        return LaneEstimate(
            left,
            right,
            offset=float(mean[0]),
            heading=float(mean[1]),
            curvature=float(2 * mean[2]),
            width=width,
            confidence=min(1.0, support),
        )


@dataclass
class LaneTracker:
    """Kalman filter over offset, heading and curvature.

    Between frames the lane moves in a known way: driving forward turns
    heading into offset and curvature into heading. That lets the filter
    coast through a few frames where the paint is worn or hidden.
    """

    process_std: tuple[float, float, float] = (0.03, 0.006, 0.0004)
    measurement_std: tuple[float, float, float] = (0.08, 0.015, 0.0012)
    max_missed: int = 10
    state: np.ndarray | None = None
    cov: np.ndarray = field(default_factory=lambda: np.eye(3))
    width: float = 3.6
    missed: int = 0

    def predict(self, distance: float, yaw_change: float = 0.0) -> None:
        if self.state is None:
            return
        d = distance
        f = np.array([[1, d, d * d / 2], [0, 1, d], [0, 0, 1]])
        self.state = f @ self.state - np.array([0.0, yaw_change, 0.0])
        self.cov = f @ self.cov @ f.T + np.diag(np.square(self.process_std))

    def update(self, measured: LaneEstimate | None) -> LaneEstimate | None:
        if measured is None:
            self.missed += 1
            if self.missed > self.max_missed:
                self.state = None
            return self.estimate()
        z = np.array([measured.offset, measured.heading, measured.curvature])
        trust = max(measured.confidence, 0.1)
        r = np.diag(np.square(self.measurement_std)) / trust
        if self.state is None:
            self.state, self.cov = z, r.copy()
            self.width = measured.width
            self.missed = 0
            return self.estimate(measured)
        innovation = z - self.state
        s = self.cov + r
        nis = float(innovation @ np.linalg.solve(s, innovation))
        if nis > 25.0:
            # A lane change swaps lanes: the offset jumps by one lane width.
            jump = innovation[0]
            if abs(abs(jump) - self.width) < 0.8:
                self.state = z
                self.cov = r.copy()
                self.missed = 0
                return self.estimate(measured)
            self.missed += 1
            if self.missed > self.max_missed:
                self.state = None
            return self.estimate()
        gain = np.linalg.solve(s, self.cov).T
        self.state = self.state + gain @ innovation
        self.cov = (np.eye(3) - gain) @ self.cov
        self.width += 0.1 * (measured.width - self.width)
        self.missed = 0
        return self.estimate(measured)

    def estimate(self, source: LaneEstimate | None = None) -> LaneEstimate | None:
        if self.state is None:
            return None
        return LaneEstimate(
            left=source.left if source else None,
            right=source.right if source else None,
            offset=float(self.state[0]),
            heading=float(self.state[1]),
            curvature=float(self.state[2]),
            width=self.width,
            confidence=math.exp(-self.missed / 5) if source is None else 1.0,
        )


@dataclass(frozen=True)
class DepartureWarning:
    side: str
    seconds: float


def lane_departure(
    lane: LaneEstimate,
    speed: float,
    car_width: float = 1.8,
    horizon: float = 1.0,
    turn_signal: str | None = None,
) -> DepartureWarning | None:
    """Warn when a wheel will cross a line within ``horizon`` seconds.

    Silent when the driver signals towards that side.
    """
    half_gap = lane.width / 2 - car_width / 2
    # Position of the car relative to the lane centre, left positive.
    position = -lane.offset
    drift = -lane.heading * speed
    for side, sign in (("left", 1.0), ("right", -1.0)):
        room = half_gap - sign * position
        rate = sign * drift
        if room <= 0:
            seconds = 0.0
        elif rate > 0.05:
            seconds = room / rate
        else:
            continue
        if seconds <= horizon and turn_signal != side:
            return DepartureWarning(side, seconds)
    return None
