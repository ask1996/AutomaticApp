"""Vehicle detection with HOG features and a linear SVM.

This was the standard approach before deep networks took over. It is far
weaker than a modern detector, but it trains in seconds on a CPU and every
number in it can be looked at.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .camera import Camera, bilinear_sample
from .filters import sobel, to_gray
from .scene import Renderer, random_scene

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class HogConfig:
    cell: int = 6
    block: int = 2
    bins: int = 9
    window: tuple[int, int] = (36, 48)  # rows, cols

    def __post_init__(self) -> None:
        if self.window[0] % self.cell or self.window[1] % self.cell:
            raise ValueError("the window must be a whole number of cells")

    @property
    def cells(self) -> tuple[int, int]:
        return self.window[0] // self.cell, self.window[1] // self.cell

    @property
    def length(self) -> int:
        rows, cols = self.cells
        b = self.block
        return (rows - b + 1) * (cols - b + 1) * b * b * self.bins


def cell_histograms(gray: np.ndarray, config: HogConfig) -> np.ndarray:
    """Gradient-direction histogram of every cell, shape (rows, cols, bins)."""
    gx, gy = sobel(gray)
    magnitude = np.hypot(gx, gy)
    angle = np.mod(np.arctan2(gy, gx), math.pi) / math.pi * config.bins - 0.5
    low = np.floor(angle).astype(int)
    frac = angle - low
    rows, cols = gray.shape[0] // config.cell, gray.shape[1] // config.cell
    h, w = rows * config.cell, cols * config.cell
    r = np.arange(h) // config.cell
    c = np.arange(w) // config.cell
    cell_index = (r[:, None] * cols + c[None, :]).ravel()
    out = np.zeros(rows * cols * config.bins)
    for offset, weight in ((0, 1 - frac), (1, frac)):
        b = ((low + offset) % config.bins)[:h, :w].ravel()
        out += np.bincount(
            cell_index * config.bins + b,
            weights=(magnitude * weight)[:h, :w].ravel(),
            minlength=len(out),
        )
    return out.reshape(rows, cols, config.bins)


def block_features(cells: np.ndarray, config: HogConfig) -> np.ndarray:
    """Contrast-normalised blocks, shape (rows, cols, block * block * bins)."""
    b = config.block
    rows, cols = cells.shape[0] - b + 1, cells.shape[1] - b + 1
    parts = [cells[i : i + rows, j : j + cols] for i in range(b) for j in range(b)]
    blocks = np.concatenate(parts, axis=-1)
    blocks = blocks / np.sqrt((blocks**2).sum(axis=-1, keepdims=True) + 1e-3)
    blocks = np.minimum(blocks, 0.2)
    return blocks / np.sqrt((blocks**2).sum(axis=-1, keepdims=True) + 1e-3)


def hog(patch: np.ndarray, config: HogConfig) -> np.ndarray:
    """Feature vector of one window-sized patch."""
    if patch.shape[:2] != config.window:
        raise ValueError(f"patch must be {config.window}, got {patch.shape[:2]}")
    return block_features(cell_histograms(to_gray(patch), config), config).ravel()


def resize(image: np.ndarray, rows: int, cols: int) -> np.ndarray:
    v = (np.arange(rows) + 0.5) * image.shape[0] / rows - 0.5
    u = (np.arange(cols) + 0.5) * image.shape[1] / cols - 0.5
    v = np.clip(v, 0, image.shape[0] - 1)
    u = np.clip(u, 0, image.shape[1] - 1)
    uu, vv = np.meshgrid(u, v)
    return bilinear_sample(image, uu, vv)


def crop(image: np.ndarray, box: Box, config: HogConfig) -> np.ndarray:
    """Cut out a box and scale it to the detector window."""
    u = np.linspace(box[0], box[2], config.window[1])
    v = np.linspace(box[1], box[3], config.window[0])
    uu, vv = np.meshgrid(
        np.clip(u, 0, image.shape[1] - 1), np.clip(v, 0, image.shape[0] - 1)
    )
    return bilinear_sample(image, uu, vv)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Overlap of every box in ``a`` with every box in ``b``."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.maximum(high - low, 0), axis=-1)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=-1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=-1)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-12)


def non_max_suppression(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_limit: float = 0.3,
    contained_limit: float = 0.6,
) -> list[int]:
    """Indices of the boxes to keep, best first.

    A small box mostly inside a better one is dropped too: a car's bumper
    often looks like a small car and has a low IoU with the whole car.
    """
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    order = list(np.argsort(-np.asarray(scores), kind="stable"))
    keep: list[int] = []
    while order:
        best = order.pop(0)
        keep.append(int(best))
        if not order:
            break
        overlap = box_iou(boxes[[best]], boxes[order])[0]
        shared = overlap * (area[best] + area[order]) / (1 + overlap)
        inside = shared / np.minimum(area[best], area[order])
        keep_mask = (overlap <= iou_limit) & (inside <= contained_limit)
        order = [i for i, ok in zip(order, keep_mask, strict=True) if ok]
    return keep


@dataclass
class LinearSVM:
    """Linear classifier trained with the Pegasos subgradient method."""

    regularization: float = 1e-3
    epochs: int = 40
    seed: int = 0
    weights: np.ndarray | None = None
    bias: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> LinearSVM:
        """Train on features ``x`` with labels ``y`` of +1 and -1."""
        y = np.asarray(y, dtype=float)
        if set(np.unique(y)) != {-1.0, 1.0}:
            raise ValueError("labels must contain both +1 and -1")
        rng = np.random.default_rng(self.seed)
        n, d = x.shape
        # Without this the larger class would decide the boundary.
        balance = np.where(y > 0, n / (2 * (y > 0).sum()), n / (2 * (y < 0).sum()))
        w, b = np.zeros(d), 0.0
        w_sum, b_sum, averaged = np.zeros(d), 0.0, 0
        step = 0
        batch = min(32, n)
        for epoch in range(self.epochs):
            for start in range(0, n, batch):
                step += 1
                index = rng.integers(0, n, batch) if start else rng.permutation(n)
                index = index[:batch]
                rate = 1.0 / (self.regularization * (step + 50))
                margin = y[index] * (x[index] @ w + b)
                hot = margin < 1
                pull = balance[index][hot] * y[index][hot]
                w = (1 - rate * self.regularization) * w
                w = w + rate / batch * (pull @ x[index][hot])
                b = b + min(rate, 1.0) / batch * pull.sum()
                if epoch >= self.epochs // 2:
                    w_sum += w
                    b_sum += b
                    averaged += 1
        self.weights = w_sum / averaged
        self.bias = float(b_sum / averaged)
        return self

    def decision(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("train or load the classifier first")
        return x @ self.weights + self.bias


@dataclass(frozen=True)
class Detection:
    """A detected object; position fields are filled in when known."""

    box: Box
    score: float
    kind: str = "car"
    x: float | None = None
    y: float | None = None


@dataclass
class VehicleDetector:
    """Slides one window over an image pyramid."""

    config: HogConfig = field(default_factory=HogConfig)
    svm: LinearSVM = field(default_factory=LinearSVM)
    threshold: float = 0.7
    scale_step: float = 1.2

    def detect(
        self, image: np.ndarray, camera: Camera | None = None
    ) -> list[Detection]:
        gray = to_gray(image)
        boxes, scores = self._scan(gray)
        if len(boxes) == 0:
            return []
        if camera is not None:
            ok = self._plausible(boxes, camera)
            boxes, scores = boxes[ok], scores[ok]
        keep = non_max_suppression(boxes, scores)
        out = []
        for i in keep:
            box = tuple(float(value) for value in boxes[i])
            x = y = None
            if camera is not None:
                foot = np.array([(box[0] + box[2]) / 2, box[3]])
                x, y = (float(value) for value in camera.pixel_to_ground(foot))
            out.append(Detection(box, float(scores[i]), x=x, y=y))
        return out

    def _scan(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        cell_rows, cell_cols = cfg.cells
        span_r, span_c = cell_rows - cfg.block + 1, cell_cols - cfg.block + 1
        weights = self.svm.weights
        if weights is None:
            raise RuntimeError("train or load the classifier first")
        w = weights.reshape(span_r, span_c, -1)
        all_boxes, all_scores = [], []
        # Start with the image enlarged so cars smaller than the window count.
        scale = 0.5
        while True:
            rows, cols = int(gray.shape[0] / scale), int(gray.shape[1] / scale)
            if rows < cfg.window[0] or cols < cfg.window[1]:
                break
            level = resize(gray, rows, cols)
            blocks = block_features(cell_histograms(level, cfg), cfg)
            nr = blocks.shape[0] - span_r + 1
            nc = blocks.shape[1] - span_c + 1
            score = np.full((nr, nc), self.svm.bias)
            for i in range(span_r):
                for j in range(span_c):
                    score += blocks[i : i + nr, j : j + nc] @ w[i, j]
            r, c = np.nonzero(score > self.threshold)
            if len(r):
                left, top = c * cfg.cell * scale, r * cfg.cell * scale
                size = (cfg.window[1] * scale, cfg.window[0] * scale)
                all_boxes.append(
                    np.column_stack([left, top, left + size[0], top + size[1]])
                )
                all_scores.append(score[r, c])
            scale *= self.scale_step
        if not all_boxes:
            return np.zeros((0, 4)), np.zeros(0)
        return np.vstack(all_boxes), np.concatenate(all_scores)

    @staticmethod
    def _plausible(boxes: np.ndarray, camera: Camera) -> np.ndarray:
        """Drop boxes whose size makes no sense for a car standing there."""
        foot = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
        ground = camera.pixel_to_ground(foot)
        distance = ground[:, 0] - camera.position[0]
        seen = np.isfinite(distance) & (distance > 2)
        tall = (boxes[:, 3] - boxes[:, 1]) * np.where(seen, distance, 0)
        meters = tall / camera.intrinsics.fy
        return seen & (meters > 0.8) & (meters < 4.5)

    def save(self, path: str | Path) -> None:
        if self.svm.weights is None:
            raise RuntimeError("nothing to save, the classifier is not trained")
        payload = {
            "type": "sdcar/hog-svm",
            "version": 1,
            "cell": self.config.cell,
            "block": self.config.block,
            "bins": self.config.bins,
            "window": list(self.config.window),
            "threshold": self.threshold,
            "bias": self.svm.bias,
            "weights": self.svm.weights.tolist(),
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> VehicleDetector:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("type") != "sdcar/hog-svm":
            raise ValueError(f"{path} is not a saved vehicle detector")
        rows, cols = data["window"]
        config = HogConfig(data["cell"], data["block"], data["bins"], (rows, cols))
        weights = np.array(data["weights"], dtype=float)
        if len(weights) != config.length:
            raise ValueError("weight count does not match the HOG settings")
        svm = LinearSVM(weights=weights, bias=float(data["bias"]))
        return cls(config, svm, float(data["threshold"]))


def pad_to_aspect(box: Box, aspect: float, margin: float = 0.08) -> Box:
    """Grow a box to the window's shape so cars aren't stretched."""
    u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    w = (box[2] - box[0]) * (1 + 2 * margin)
    h = (box[3] - box[1]) * (1 + 2 * margin)
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    return u - w / 2, v - h / 2, u + w / 2, v + h / 2


def training_patches(
    camera: Camera,
    config: HogConfig,
    n_scenes: int,
    seed: int = 0,
    weathers: Sequence[str] = ("clear", "fog", "rain"),
) -> tuple[np.ndarray, np.ndarray]:
    """HOG features and +1/-1 labels cut from rendered scenes."""
    rng = np.random.default_rng(seed)
    renderer = Renderer(camera, seed)
    aspect = config.window[1] / config.window[0]
    features, labels = [], []
    for i in range(n_scenes):
        scene = random_scene(rng, int(rng.integers(1, 5)), weathers[i % len(weathers)])
        frame = renderer.render(scene)
        truth = [b for b in frame.boxes if b is not None and b[3] - b[1] >= 12]
        gray = to_gray(frame.image)
        for box in truth:
            for _ in range(3):
                shift = rng.uniform(-0.05, 0.05, 2) * (box[2] - box[0])
                moved = tuple(float(v) for v in np.array(box) + np.tile(shift, 2))
                padded = pad_to_aspect(moved, aspect, rng.uniform(0.03, 0.12))
                patch = crop(gray, padded, config)
                for view in (patch, patch[:, ::-1]):
                    features.append(hog(view, config))
                    labels.append(1)
        for box in _background_boxes(rng, gray.shape, truth, aspect, 14):
            features.append(hog(crop(gray, box, config), config))
            labels.append(-1)
    return np.array(features), np.array(labels)


def _background_boxes(
    rng: np.random.Generator,
    shape: tuple[int, int],
    truth: Iterable[Box],
    aspect: float,
    count: int,
) -> list[Box]:
    truth = np.array(list(truth), dtype=float).reshape(-1, 4)
    out: list[Box] = []
    for _ in range(count * 10):
        h = rng.uniform(18, shape[0] * 0.6)
        w = h * aspect
        if w >= shape[1]:
            continue
        u, v = rng.uniform(0, shape[1] - w), rng.uniform(0, shape[0] - h)
        box = (u, v, u + w, v + h)
        if len(truth) and box_iou(np.array([box]), truth).max() > 0.25:
            continue
        out.append(box)
        if len(out) == count:
            break
    return out


def train_detector(
    camera: Camera, n_scenes: int = 40, seed: int = 0, mining_rounds: int = 2
) -> VehicleDetector:
    """Train on rendered scenes, then again on the detector's own mistakes."""
    detector = VehicleDetector()
    x, y = training_patches(camera, detector.config, n_scenes, seed)
    detector.svm.fit(x, y)
    rng = np.random.default_rng(seed + 1)
    renderer = Renderer(camera, seed + 1)
    for _ in range(mining_rounds):
        hard = []
        for _ in range(max(4, n_scenes // 4)):
            frame = renderer.render(random_scene(rng, 3))
            gray = to_gray(frame.image)
            truth = np.array([b for b in frame.boxes if b is not None]).reshape(-1, 4)
            for found in detector.detect(frame.image):
                if len(truth) and box_iou(np.array([found.box]), truth).max() > 0.2:
                    continue
                hard.append(
                    hog(crop(gray, found.box, detector.config), detector.config)
                )
        if not hard:
            break
        x = np.vstack([x, np.array(hard)])
        y = np.concatenate([y, -np.ones(len(hard), dtype=int)])
        detector.svm.fit(x, y)
    return detector
