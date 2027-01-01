"""Scores for detectors and trackers."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .assignment import gated_assignment
from .pointcloud import OrientedBox
from .signals import polygon_area


def clip_polygon(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Intersection of two convex counter-clockwise polygons."""
    output = [np.asarray(p, dtype=float) for p in subject]
    for a, b in zip(clip, np.roll(clip, -1, axis=0), strict=True):
        if not output:
            break
        points, output = output, []
        edge = b - a

        def side(p: np.ndarray, a: np.ndarray = a, edge: np.ndarray = edge) -> float:
            return edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0])

        for i, current in enumerate(points):
            previous = points[i - 1]
            now, before = side(current), side(previous)
            if (now >= 0) != (before >= 0):
                t = before / (before - now)
                output.append(previous + t * (current - previous))
            if now >= 0:
                output.append(current)
    return np.array(output).reshape(-1, 2)


def rotated_iou(a: OrientedBox, b: OrientedBox) -> float:
    """Overlap of two boxes seen from above, taking heading into account."""
    reach = (math.hypot(a.length, a.width) + math.hypot(b.length, b.width)) / 2
    if math.hypot(a.x - b.x, a.y - b.y) > reach:
        return 0.0
    shared = clip_polygon(a.footprint(), b.footprint())
    if len(shared) < 3:
        return 0.0
    inter = polygon_area(shared)
    return inter / (a.length * a.width + b.length * b.width - inter)


def iou_3d(a: OrientedBox, b: OrientedBox) -> float:
    top = min(a.z + a.height, b.z + b.height)
    overlap = max(0.0, top - max(a.z, b.z))
    flat = rotated_iou(a, b)
    area_a, area_b = a.length * a.width, b.length * b.width
    inter = flat * (area_a + area_b) / (1 + flat) * overlap
    return inter / (area_a * a.height + area_b * b.height - inter)


@dataclass(frozen=True)
class PrecisionRecall:
    precision: np.ndarray
    recall: np.ndarray
    average_precision: float


def precision_recall(
    scores: Sequence[float], correct: Sequence[bool], truth_count: int
) -> PrecisionRecall:
    """Precision-recall curve and its area.

    ``scores`` and ``correct`` list every detection over all frames.
    """
    if truth_count <= 0:
        raise ValueError("need at least one true object")
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    hit = np.asarray(correct, dtype=bool)[order]
    tp, fp = np.cumsum(hit), np.cumsum(~hit)
    recall = tp / truth_count
    precision = tp / np.maximum(tp + fp, 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    steps = np.diff(np.concatenate([[0.0], recall]))
    return PrecisionRecall(precision, recall, float((envelope * steps).sum()))


def match_detections(
    overlap: np.ndarray, scores: Sequence[float], limit: float
) -> list[bool]:
    """Greedy matching by score: which detections (rows) hit a free truth."""
    taken = np.zeros(overlap.shape[1], dtype=bool)
    correct = [False] * overlap.shape[0]
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        free = np.where(taken, -1.0, overlap[i])
        if len(free) and free.max() >= limit:
            taken[int(free.argmax())] = True
            correct[int(i)] = True
    return correct


@dataclass
class TrackingScore:
    """CLEAR MOT scores plus IDF1, accumulated frame by frame."""

    max_distance: float = 2.0
    truths: int = 0
    misses: int = 0
    false_alarms: int = 0
    switches: int = 0
    matches: int = 0
    distance_sum: float = 0.0
    track_count: int = 0
    _current: dict[Hashable, int] = field(default_factory=dict)
    _pairs: dict[tuple[Hashable, int], int] = field(default_factory=dict)

    def add(
        self,
        truth: dict[Hashable, tuple[float, float]],
        tracks: dict[int, tuple[float, float]],
    ) -> None:
        """Score one frame. Both arguments map an id to a position."""
        truth_ids, track_ids = list(truth), list(tracks)
        cost = np.full((len(truth_ids), len(track_ids)), np.inf)
        for i, t in enumerate(truth_ids):
            for j, k in enumerate(track_ids):
                d = math.dist(truth[t], tracks[k])
                if d <= self.max_distance:
                    # Prefer last frame's partner, so ties aren't switches.
                    same = self._current.get(t) == k
                    cost[i, j] = d - (self.max_distance if same else 0.0)
        shifted = cost + self.max_distance
        found, missed, extra = gated_assignment(shifted, 2 * self.max_distance)
        for i, j in found:
            t, k = truth_ids[i], track_ids[j]
            if t in self._current and self._current[t] != k:
                self.switches += 1
            self._current[t] = k
            self._pairs[t, k] = self._pairs.get((t, k), 0) + 1
            self.distance_sum += math.dist(truth[t], tracks[k])
        self.matches += len(found)
        self.misses += len(missed)
        self.false_alarms += len(extra)
        self.truths += len(truth_ids)
        self.track_count += len(track_ids)

    @property
    def mota(self) -> float:
        if self.truths == 0:
            return math.nan
        errors = self.misses + self.false_alarms + self.switches
        return 1 - errors / self.truths

    @property
    def motp(self) -> float:
        """Mean distance of matched pairs in metres (lower is better)."""
        return self.distance_sum / self.matches if self.matches else math.nan

    @property
    def idf1(self) -> float:
        """How long tracks keep the right identity, 0..1."""
        if not self._pairs:
            return 0.0
        truth_ids = sorted({t for t, _ in self._pairs}, key=str)
        track_ids = sorted({k for _, k in self._pairs})
        high = max(self._pairs.values())
        cost = np.full((len(truth_ids), len(track_ids)), float(high))
        for (t, k), n in self._pairs.items():
            cost[truth_ids.index(t), track_ids.index(k)] = high - n
        pairs, _, _ = gated_assignment(cost, high)
        same = sum(high - cost[i, j] for i, j in pairs)
        return float(2 * same / (self.truths + self.track_count))

    def summary(self) -> dict[str, float]:
        return {
            "mota": self.mota,
            "motp_m": self.motp,
            "idf1": self.idf1,
            "misses": self.misses,
            "false_alarms": self.false_alarms,
            "id_switches": self.switches,
        }
