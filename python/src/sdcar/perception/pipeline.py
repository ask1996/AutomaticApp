"""Runs the camera and LiDAR parts together on a simulated drive."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .camera import Camera, Intrinsics
from .detector import Detection, VehicleDetector, box_iou
from .lanes import DepartureWarning, LaneDetector, LaneEstimate, LaneTracker
from .lanes import lane_departure as check_departure
from .lidar import Lidar, LidarConfig
from .metrics import TrackingScore
from .pointcloud import LidarDetector, OrientedBox
from .scene import Renderer, Scene, SceneObject, TrafficLight, Weather
from .signals import LightStateFilter, detect_lights
from .tracking import MultiObjectTracker, Track

log = logging.getLogger(__name__)


def default_camera() -> Camera:
    return Camera(Intrinsics.from_fov(320, 200, 70.0), pitch=0.06)


@dataclass
class FusedObject:
    """A LiDAR track, with the camera box that backs it up if there is one."""

    track: Track
    image_box: tuple[float, float, float, float] | None
    camera_score: float


@dataclass
class PerceptionOutput:
    lane: LaneEstimate | None
    departure: DepartureWarning | None
    objects: list[FusedObject]
    light: str
    lead_distance: float | None
    seconds: float


def project_box(camera: Camera, box: OrientedBox) -> tuple[float, ...] | None:
    """Image rectangle round a 3-D box, or None when it is out of view."""
    base = box.footprint()
    corners = np.vstack(
        [
            np.column_stack([base, np.full(4, box.z)]),
            np.column_stack([base, np.full(4, box.z + box.height)]),
        ]
    )
    uv, _ = camera.project(corners)
    if not np.isfinite(uv).all():
        return None
    k = camera.intrinsics
    low = np.maximum(uv.min(axis=0), 0)
    high = np.minimum(uv.max(axis=0), [k.width, k.height])
    if (high <= low).any():
        return None
    return float(low[0]), float(low[1]), float(high[0]), float(high[1])


def associate(
    camera: Camera,
    tracks: list[Track],
    detections: list[Detection],
    min_iou: float = 0.25,
) -> list[FusedObject]:
    """Pair every track with the best overlapping camera detection."""
    out = []
    for track in tracks:
        box = project_box(camera, track.as_box())
        score = 0.0
        if box is not None and detections:
            overlap = box_iou(np.array([box]), np.array([d.box for d in detections]))[0]
            best = int(overlap.argmax())
            if overlap[best] >= min_iou:
                score = detections[best].score
        out.append(FusedObject(track, box, score))
    return out


@dataclass
class PerceptionPipeline:
    camera: Camera = field(default_factory=default_camera)
    vehicle_detector: VehicleDetector | None = None
    lidar_detector: LidarDetector = field(default_factory=LidarDetector)
    tracker: MultiObjectTracker = field(default_factory=MultiObjectTracker)
    lane_tracker: LaneTracker = field(default_factory=LaneTracker)
    light_filter: LightStateFilter = field(default_factory=LightStateFilter)

    def __post_init__(self) -> None:
        self.lane_detector = LaneDetector(self.camera)
        self._lane: LaneEstimate | None = None

    def process(
        self,
        image: np.ndarray,
        points: np.ndarray,
        dt: float,
        speed: float,
        yaw_rate: float = 0.0,
    ) -> PerceptionOutput:
        started = time.perf_counter()
        self.lane_tracker.predict(speed * dt, yaw_rate * dt)
        seen = self.lane_detector.detect(image, self._lane)
        self._lane = self.lane_tracker.update(seen)
        boxes = self.lidar_detector.detect(points)
        tracks = self.tracker.step(boxes, dt)
        found: list[Detection] = []
        if self.vehicle_detector is not None:
            found = self.vehicle_detector.detect(image, self.camera)
        objects = associate(self.camera, tracks, found)
        lights = detect_lights(image, self.camera.horizon_row())
        light = self.light_filter.update(lights)
        departure = check_departure(self._lane, speed) if self._lane else None
        return PerceptionOutput(
            self._lane,
            departure,
            objects,
            light,
            self.lead_distance(tracks),
            time.perf_counter() - started,
        )

    def lead_distance(self, tracks: list[Track]) -> float | None:
        """Gap to the nearest tracked object in our lane."""
        lane = self._lane
        best = None
        for track in tracks:
            x, y = track.position
            if x <= 0:
                continue
            center = lane.center(x) if lane else 0.0
            half = (lane.width if lane else 3.6) / 2
            if abs(y - center) > half:
                continue
            gap = x - track.length / 2 - 3.8
            if best is None or gap < best:
                best = gap
        return best


def demo_scene(weather: str = "clear") -> Scene:
    """Follow a car, with one overtaking, one parked and a pedestrian."""
    make = SceneObject.make
    return Scene(
        objects=[
            make("car", 22, 0.0, speed=13, color=(0.7, 0.1, 0.1), object_id=1),
            make("car", 9, 3.6, speed=17, color=(0.1, 0.2, 0.7), object_id=2),
            make("truck", 42, 3.6, speed=11, color=(0.8, 0.8, 0.75), object_id=3),
            make("car", 48, -4.6, speed=0, color=(0.2, 0.5, 0.3), object_id=4),
            make("pedestrian", 40, -6.5, yaw=math.pi, speed=1.4, object_id=5),
        ],
        lights=[TrafficLight(75, -3.2, 4.2, "green")],
        weather=Weather.preset(weather),
    )


@dataclass
class DriveReport:
    frames: int
    lane_error: float
    lane_found: float
    tracking: dict[str, float]
    light_accuracy: float
    lead_error: float
    frame_time: float

    def lines(self) -> list[str]:
        return [
            f"frames            {self.frames}",
            f"lane found        {self.lane_found:.0%}",
            f"lane error 15 m   {self.lane_error:.3f} m",
            f"lead gap error    {self.lead_error:.2f} m",
            f"MOTA / IDF1       {self.tracking['mota']:.2f}"
            f" / {self.tracking['idf1']:.2f}",
            f"track error       {self.tracking['motp_m']:.2f} m",
            f"identity switches {self.tracking['id_switches']:.0f}",
            f"light correct     {self.light_accuracy:.0%}",
            f"time per frame    {self.frame_time * 1000:.0f} ms",
        ]


def simulate_drive(
    scene: Scene,
    frames: int = 40,
    dt: float = 0.1,
    ego_speed: float = 13.0,
    detector: VehicleDetector | None = None,
    seed: int = 0,
) -> DriveReport:
    """Drive straight through a scene and compare perception with the truth."""
    pipeline = PerceptionPipeline(vehicle_detector=detector)
    renderer = Renderer(pipeline.camera, seed)
    lidar = Lidar(LidarConfig(), seed)
    score = TrackingScore(max_distance=2.5)
    lane_errors, lead_errors, times = [], [], []
    light_right = light_total = 0
    for index in range(frames):
        frame = renderer.render(scene)
        cloud = lidar.scan(scene.objects)
        out = pipeline.process(frame.image, cloud.points, dt, ego_speed)
        times.append(out.seconds)
        if out.lane is not None:
            truth = float(scene.lane.center(15.0))
            lane_errors.append(abs(out.lane.center(15.0) - truth))
        if index >= 5:
            # Only objects the scanner can see at all count as truth.
            hits = np.bincount(cloud.labels + 1, minlength=len(scene.objects) + 1)[1:]
            visible = {
                obj.object_id: (obj.x, obj.y)
                for obj, n in zip(scene.objects, hits, strict=True)
                if n >= 12 and math.hypot(obj.x, obj.y) < 55
            }
            tracked = {
                o.track.track_id: o.track.position
                for o in out.objects
                if math.hypot(*o.track.position) < 55
            }
            score.add(visible, tracked)
            lead = _true_lead(scene)
            if lead is not None and out.lead_distance is not None:
                lead_errors.append(abs(lead - out.lead_distance))
            for light in scene.lights:
                if 12 < light.x < 30:  # farther off, a lamp is under a pixel
                    light_total += 1
                    light_right += out.light == light.state
        scene = scene.advanced(dt, ego_speed)
        log.debug("frame %d: %d objects", index, len(out.objects))
    return DriveReport(
        frames,
        float(np.mean(lane_errors)) if lane_errors else math.nan,
        len(lane_errors) / frames,
        score.summary(),
        light_right / light_total if light_total else math.nan,
        float(np.mean(lead_errors)) if lead_errors else math.nan,
        float(np.mean(times)),
    )


def _true_lead(scene: Scene) -> float | None:
    gaps = [
        obj.x - obj.length / 2 - 3.8
        for obj in scene.objects
        if obj.x > 0 and abs(obj.y - float(scene.lane.center(obj.x))) < 1.8
    ]
    return min(gaps) if gaps else None
