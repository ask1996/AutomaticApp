"""A synthetic road scene and a small software renderer.

Real driving footage can't be checked into the repository, and it has no
exact ground truth anyway. Here the lane shape and every object's position
are known, so a detector's output can be compared with the truth in metres.

Images are float RGB in 0..1 with shape (height, width, 3).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .camera import Camera
from .filters import gaussian_blur

ASPHALT = (0.32, 0.32, 0.34)
GRASS = (0.25, 0.42, 0.20)
PAINT = (0.93, 0.93, 0.90)
SKY_TOP = (0.40, 0.58, 0.85)
SKY_LOW = (0.75, 0.83, 0.92)

LIGHT_COLORS = {
    "red": (0.95, 0.10, 0.08),
    "yellow": (0.98, 0.80, 0.10),
    "green": (0.10, 0.90, 0.35),
}
SIZES = {
    "car": (4.4, 1.8, 1.5),
    "truck": (8.5, 2.5, 3.2),
    "pedestrian": (0.5, 0.6, 1.75),
    "cyclist": (1.8, 0.6, 1.7),
}


@dataclass(frozen=True)
class LaneGeometry:
    """Lane centre line ``y = offset + heading x + curvature x^2 / 2 + rate x^3 / 6``.

    ``offset`` is where the lane centre is relative to the car: positive
    means the centre is to the left, so the car sits right of it.
    """

    offset: float = 0.0
    heading: float = 0.0
    curvature: float = 0.0
    curvature_rate: float = 0.0
    lane_width: float = 3.6
    lanes_left: int = 1
    lanes_right: int = 0

    def center(self, x: np.ndarray | float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return (
            self.offset
            + self.heading * x
            + self.curvature * x**2 / 2
            + self.curvature_rate * x**3 / 6
        )

    def lateral(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Signed distance left of the ego lane's centre."""
        slope = self.heading + self.curvature * x + self.curvature_rate * x**2 / 2
        return (y - self.center(x)) / np.sqrt(1 + slope**2)

    def boundaries(self) -> list[float]:
        """Lateral positions of all lane lines, right to left."""
        half = self.lane_width / 2
        return [
            -half + self.lane_width * i
            for i in range(-self.lanes_right, self.lanes_left + 2)
        ]


@dataclass(frozen=True)
class SceneObject:
    """An upright box on the road. ``x`` and ``y`` are its centre."""

    kind: str
    x: float
    y: float
    yaw: float = 0.0
    length: float = 4.4
    width: float = 1.8
    height: float = 1.5
    color: tuple[float, float, float] = (0.7, 0.1, 0.1)
    speed: float = 0.0
    object_id: int = 0

    @classmethod
    def make(cls, kind: str, x: float, y: float, **kwargs) -> SceneObject:
        if kind not in SIZES:
            raise ValueError(f"unknown object kind {kind!r}")
        length, width, height = SIZES[kind]
        size = {"length": length, "width": width, "height": height}
        return cls(kind, x, y, **{**size, **kwargs})

    def footprint(self) -> np.ndarray:
        """Four ground corners, counter-clockwise from front left."""
        dx, dy = self.length / 2, self.width / 2
        local = np.array([[dx, dy], [-dx, dy], [-dx, -dy], [dx, -dy]])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return local @ np.array([[c, s], [-s, c]]) + [self.x, self.y]

    def corners(self) -> np.ndarray:
        """Eight corners: the footprint at z = 0, then at the roof."""
        base = self.footprint()
        return np.vstack(
            [
                np.column_stack([base, np.zeros(4)]),
                np.column_stack([base, np.full(4, self.height)]),
            ]
        )

    def advanced(self, dt: float) -> SceneObject:
        return replace(
            self,
            x=self.x + self.speed * math.cos(self.yaw) * dt,
            y=self.y + self.speed * math.sin(self.yaw) * dt,
        )


@dataclass(frozen=True)
class TrafficLight:
    x: float
    y: float
    z: float = 5.0
    state: str = "red"
    radius: float = 0.15

    def lamp_centers(self) -> dict[str, tuple[float, float, float]]:
        gap = self.radius * 2.6
        return {
            "red": (self.x, self.y, self.z + gap),
            "yellow": (self.x, self.y, self.z),
            "green": (self.x, self.y, self.z - gap),
        }


@dataclass(frozen=True)
class Weather:
    """Things that make the picture harder to read."""

    brightness: float = 1.0
    fog_density: float = 0.0  # 1/m; 0.02 hides most things past 100 m
    noise_std: float = 0.01
    rain_streaks: int = 0
    blur_sigma: float = 0.0
    headlights: bool = False

    @classmethod
    def preset(cls, name: str) -> Weather:
        presets = {
            "clear": cls(),
            "fog": cls(brightness=0.95, fog_density=0.025, noise_std=0.012),
            "rain": cls(brightness=0.75, noise_std=0.02, rain_streaks=180),
            "night": cls(brightness=0.22, noise_std=0.015, headlights=True),
        }
        if name not in presets:
            raise ValueError(f"unknown weather {name!r}, pick from {sorted(presets)}")
        return presets[name]


@dataclass
class Scene:
    lane: LaneGeometry = field(default_factory=LaneGeometry)
    objects: list[SceneObject] = field(default_factory=list)
    lights: list[TrafficLight] = field(default_factory=list)
    weather: Weather = field(default_factory=Weather)
    dash_length: float = 3.0
    dash_gap: float = 6.0
    travelled: float = 0.0  # shifts the dashes, so a moving car sees them move

    def advanced(self, dt: float, ego_speed: float) -> Scene:
        """The scene ``dt`` later, seen from a car going straight on."""
        shift = ego_speed * dt
        moved = []
        for obj in self.objects:
            new = obj.advanced(dt)
            moved.append(replace(new, x=new.x - shift))
        lights = [replace(light, x=light.x - shift) for light in self.lights]
        return replace(
            self, objects=moved, lights=lights, travelled=self.travelled + shift
        )


@dataclass
class RenderedFrame:
    image: np.ndarray
    depth: np.ndarray  # metres along the optical axis, inf for sky
    object_ids: np.ndarray  # index into scene.objects, -1 for background
    boxes: list[tuple[float, float, float, float] | None]


def fill_polygon_mask(
    polygon: np.ndarray, height: int, width: int
) -> tuple[slice, slice, np.ndarray] | None:
    """Pixels inside a convex polygon, as (rows, cols, mask of that window)."""
    if not np.isfinite(polygon).all():
        return None
    u0 = max(int(math.floor(polygon[:, 0].min())), 0)
    u1 = min(int(math.ceil(polygon[:, 0].max())) + 1, width)
    v0 = max(int(math.floor(polygon[:, 1].min())), 0)
    v1 = min(int(math.ceil(polygon[:, 1].max())) + 1, height)
    if u0 >= u1 or v0 >= v1:
        return None
    vv, uu = np.mgrid[v0:v1, u0:u1]
    nxt = np.roll(polygon, -1, axis=0)
    area = np.sum(polygon[:, 0] * nxt[:, 1] - nxt[:, 0] * polygon[:, 1])
    if abs(area) < 1e-9:
        return None
    sign = 1.0 if area > 0 else -1.0
    mask = np.ones(uu.shape, dtype=bool)
    for a, b in zip(polygon, nxt, strict=True):
        cross = (b[0] - a[0]) * (vv - a[1]) - (b[1] - a[1]) * (uu - a[0])
        mask &= sign * cross >= 0
    return slice(v0, v1), slice(u0, u1), mask


class Renderer:
    """Draws a :class:`Scene` through a :class:`~.camera.Camera`."""

    # Corner indices of each visible face and how brightly the sun hits it.
    _FACES = (
        ((0, 1, 5, 4), 0.85),
        ((1, 2, 6, 5), 0.95),
        ((2, 3, 7, 6), 0.75),
        ((3, 0, 4, 7), 0.90),
        ((4, 5, 6, 7), 1.10),
    )

    def __init__(self, camera: Camera, seed: int = 0) -> None:
        self.camera = camera
        self.rng = np.random.default_rng(seed)
        k = camera.intrinsics
        v, u = np.mgrid[0 : k.height, 0 : k.width].astype(float)
        pixels = np.stack([u, v], axis=-1)
        self._ground = camera.pixel_to_ground(pixels)
        rays = camera.rays(pixels)
        self._forward = rays @ camera.rotation[2]
        self._row_fraction = v / max(k.height - 1, 1)

    def render(self, scene: Scene) -> RenderedFrame:
        k = self.camera.intrinsics
        image, depth = self._background(scene)
        ids = np.full((k.height, k.width), -1, dtype=int)
        for index, obj in enumerate(scene.objects):
            self._draw_box(image, depth, ids, index, obj)
        for light in scene.lights:
            self._draw_light(image, depth, light)
        image = self._apply_weather(image, depth, scene.weather)
        boxes = [self._visible_box(ids, i) for i in range(len(scene.objects))]
        return RenderedFrame(image, depth, ids, boxes)

    def _background(self, scene: Scene) -> tuple[np.ndarray, np.ndarray]:
        x, y = self._ground[..., 0], self._ground[..., 1]
        on_ground = np.isfinite(x) & (x > 0) & (x < 400)
        t = self._row_fraction[..., None]
        image = np.array(SKY_TOP) * (1 - t) + np.array(SKY_LOW) * t
        lane = scene.lane
        gx, gy = np.where(on_ground, x, 0.0), np.where(on_ground, y, 0.0)
        side = lane.lateral(gx, gy)
        lines = lane.boundaries()
        road = (side > lines[0] - 0.8) & (side < lines[-1] + 0.8)
        image = np.where((on_ground & ~road)[..., None], GRASS, image)
        image = np.where((on_ground & road)[..., None], ASPHALT, image)
        phase = np.mod(gx + scene.travelled, scene.dash_length + scene.dash_gap)
        dash = phase < scene.dash_length
        paint = np.zeros_like(on_ground)
        for i, line in enumerate(lines):
            stripe = np.abs(side - line) < 0.075
            solid = i in (0, len(lines) - 1)
            paint |= stripe if solid else stripe & dash
        image = np.where((on_ground & paint)[..., None], PAINT, image)
        distance = np.linalg.norm(
            np.stack([gx, gy, np.zeros_like(gx)], axis=-1) - self.camera.center,
            axis=-1,
        )
        depth = np.where(on_ground, distance * self._forward, np.inf)
        return image, depth

    def _draw_box(
        self,
        image: np.ndarray,
        depth: np.ndarray,
        ids: np.ndarray,
        index: int,
        obj: SceneObject,
    ) -> None:
        corners = obj.corners()
        uv, _ = self.camera.project(corners)
        eye = self.camera.center
        for face, shade in self._FACES:
            points = corners[list(face)]
            normal = np.cross(points[1] - points[0], points[2] - points[1])
            outward = points.mean(axis=0) - corners.mean(axis=0)
            if normal @ outward < 0:
                normal = -normal
            if normal @ (eye - points[0]) <= 0:
                continue  # facing away
            found = fill_polygon_mask(uv[list(face)], *image.shape[:2])
            if found is None:
                continue
            rows, cols, mask = found
            vv, uu = np.mgrid[rows, cols]
            rays = self.camera.rays(np.stack([uu, vv], axis=-1))
            denom = rays @ normal
            denom = np.where(np.abs(denom) < 1e-9, 1e-9, denom)
            t = (normal @ (points[0] - eye)) / denom
            z = t * (rays @ self.camera.rotation[2])
            nearer = mask & (z > 0) & (z < depth[rows, cols])
            color = np.clip(np.array(obj.color) * shade, 0, 1)
            image[rows, cols][nearer] = color
            hit = eye + rays * t[..., None]
            self._draw_details(image[rows, cols], nearer, hit, obj)
            depth[rows, cols][nearer] = z[nearer]
            ids[rows, cols][nearer] = index

    @staticmethod
    def _draw_details(
        window: np.ndarray, mask: np.ndarray, hit: np.ndarray, obj: SceneObject
    ) -> None:
        """Windows, tyres and rear lights, so a car is more than a flat box."""
        if obj.kind not in ("car", "truck"):
            return
        c, s = math.cos(obj.yaw), math.sin(obj.yaw)
        dx, dy = hit[..., 0] - obj.x, hit[..., 1] - obj.y
        along = (dx * c + dy * s) / obj.length
        across = (-dx * s + dy * c) / obj.width
        up = hit[..., 2] / obj.height
        glass = (up > 0.58) & (up < 0.88) & (np.abs(across) < 0.42)
        glass |= (up > 0.58) & (up < 0.88) & (np.abs(along) < 0.3)
        window[mask & glass] = (0.10, 0.12, 0.15)
        tyre = (up < 0.2) & (np.abs(np.abs(across) - 0.4) < 0.09)
        window[mask & tyre] = (0.05, 0.05, 0.05)
        rear = (along < -0.49) & (up > 0.38) & (up < 0.52)
        rear &= np.abs(np.abs(across) - 0.38) < 0.08
        window[mask & rear] = (0.85, 0.05, 0.05)

    def _draw_light(
        self, image: np.ndarray, depth: np.ndarray, light: TrafficLight
    ) -> None:
        k = self.camera.intrinsics
        housing_w, housing_h = light.radius * 1.5, light.radius * 4.2
        corners = np.array(
            [
                [light.x, light.y + dy, light.z + dz]
                for dy, dz in (
                    (housing_w, housing_h),
                    (-housing_w, housing_h),
                    (-housing_w, -housing_h),
                    (housing_w, -housing_h),
                )
            ]
        )
        uv, z = self.camera.project(corners)
        found = fill_polygon_mask(uv, k.height, k.width)
        if found is None:
            return
        rows, cols, mask = found
        mask = mask & (depth[rows, cols] > z.min())
        image[rows, cols][mask] = (0.04, 0.04, 0.05)
        depth[rows, cols][mask] = z.min()
        vv, uu = np.mgrid[rows, cols]
        for name, center in light.lamp_centers().items():
            c_uv, c_z = self.camera.project(np.array(center))
            radius = k.fx * light.radius / c_z
            disc = (uu - c_uv[0]) ** 2 + (vv - c_uv[1]) ** 2 <= radius**2
            lit = np.array(LIGHT_COLORS[name])
            image[rows, cols][mask & disc] = lit if name == light.state else lit * 0.12

    def _apply_weather(
        self, image: np.ndarray, depth: np.ndarray, weather: Weather
    ) -> np.ndarray:
        gain = np.full(depth.shape, weather.brightness)
        if weather.headlights:
            reach = np.where(np.isfinite(depth), depth, 1e6)
            gain = gain + 0.8 * np.exp(-reach / 18.0)
        # Lamps glow by themselves; don't dim saturated bright pixels as much.
        glow = (image.max(axis=2) > 0.88) & (np.ptp(image, axis=2) > 0.5)
        gain = np.where(glow, np.maximum(gain, 0.9), gain)
        out = image * gain[..., None]
        if weather.fog_density > 0:
            reach = np.where(np.isfinite(depth), depth, 1e6)
            keep = np.exp(-weather.fog_density * reach)[..., None]
            out = out * keep + 0.78 * weather.brightness * (1 - keep)
        for _ in range(weather.rain_streaks):
            self._draw_streak(out)
        if weather.blur_sigma > 0:
            out = np.stack(
                [gaussian_blur(out[..., c], weather.blur_sigma) for c in range(3)],
                axis=-1,
            )
        if weather.noise_std > 0:
            out = out + self.rng.normal(0, weather.noise_std, out.shape)
        return np.clip(out, 0.0, 1.0)

    def _draw_streak(self, image: np.ndarray) -> None:
        h, w = image.shape[:2]
        length = int(self.rng.integers(4, 12))
        row = int(self.rng.integers(0, max(h - length, 1)))
        col = int(self.rng.integers(0, w))
        rows = np.arange(row, min(row + length, h))
        cols = np.clip(col - (rows - row) // 4, 0, w - 1)
        image[rows, cols] = image[rows, cols] * 0.75 + 0.2

    @staticmethod
    def _visible_box(
        ids: np.ndarray, index: int
    ) -> tuple[float, float, float, float] | None:
        rows, cols = np.nonzero(ids == index)
        if len(rows) == 0:
            return None
        return (
            float(cols.min()),
            float(rows.min()),
            float(cols.max() + 1),
            float(rows.max() + 1),
        )


def random_scene(
    rng: np.random.Generator, n_objects: int = 4, weather: str = "clear"
) -> Scene:
    """A plausible highway scene with cars spread over the lanes."""
    lane = LaneGeometry(
        offset=rng.uniform(-0.5, 0.5),
        heading=rng.uniform(-0.03, 0.03),
        curvature=rng.uniform(-0.003, 0.003),
        lanes_left=1,
        lanes_right=1,
    )
    objects: list[SceneObject] = []
    slots = [(lane_no, x) for lane_no in (-1, 0, 1) for x in (14, 26, 38, 52)]
    picks: Sequence[int] = rng.permutation(len(slots))[:n_objects]
    for object_id, pick in enumerate(picks):
        lane_no, x = slots[pick]
        x = x + rng.uniform(-2, 2)
        y = float(lane.center(x)) + lane_no * lane.lane_width
        color = tuple(float(c) for c in rng.uniform(0.15, 0.95, 3))
        kind = "truck" if rng.random() < 0.2 else "car"
        objects.append(
            SceneObject.make(
                kind,
                x,
                y,
                yaw=lane.heading + lane.curvature * x,
                color=color,
                speed=rng.uniform(15, 25),
                object_id=object_id,
            )
        )
    return Scene(lane=lane, objects=objects, weather=Weather.preset(weather))
