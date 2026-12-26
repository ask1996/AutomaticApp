"""Drive one brain on roads it never trained on, port of ``src/core/benchmark.js``.

A brain can learn its training road by heart. Benchmark roads use the seeds
``"<base>/bench-1"`` ... ``"<base>/bench-N"``: the same kind of road, but
never one the population trained on, so a high *worst* score is the sign a
brain has learned to drive rather than memorised a course.

Each frame runs in the same order as the browser: traffic upkeep, traffic
moves, the car moves and senses, the stall check, the time limit.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field

from ..network import NeuralNetwork
from .car import Car, ControlType
from .rng import create_rng
from .road import Road
from .traffic import TrafficGenerator, step_traffic

log = logging.getLogger(__name__)

START_Y = 100.0
STALL_FRAMES = 300
MAX_FRAMES = 3600
DEFAULT_ROADS = 10


@dataclass(frozen=True)
class RoadResult:
    seed: str
    distance: int
    outcome: str  # "crashed", "stalled" or "timeout"
    frames: int


@dataclass(frozen=True)
class Summary:
    roads: int
    mean: int
    worst: int
    best: int
    outcomes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def fitness_of(car: Car, start_y: float) -> float:
    """Furthest point reached, never negative (port of ``Genetics.fitnessOf``)."""
    return max(0.0, start_y - min(car.best_y, car.y))


def js_round(value: float) -> int:
    """``Math.round``: halves go up, unlike Python's banker's rounding."""
    return math.floor(value + 0.5)


class BenchmarkRoad:
    """One brain on one road. ``step(n)`` runs at most n frames."""

    def __init__(
        self,
        brain: NeuralNetwork,
        seed: str,
        *,
        road: Road | None = None,
        start_y: float = START_Y,
        max_frames: int = MAX_FRAMES,
        stall_frames: int = STALL_FRAMES,
        ramp_distance: float = 0,
        car_width: float = 30,
        car_height: float = 50,
    ) -> None:
        self.road = road or Road.default()
        self.seed = seed
        self.start_y = start_y
        self.max_frames = max_frames
        self.stall_frames = stall_frames
        # A copy, because feed_forward writes inputs/outputs into the brain.
        self.car = Car(
            self.road.lane_center(1),
            start_y,
            car_width,
            car_height,
            ControlType.AI,
            brain=brain.clone(),
        )
        self.generator = TrafficGenerator(
            self.road,
            create_rng(seed),
            first_row_y=start_y - 200,
            car_width=car_width,
            car_height=car_height,
            ramp_distance=ramp_distance,
        )
        self.traffic = self.generator.update(start_y)
        self.frames = 0

    @property
    def done(self) -> bool:
        return self.car.damaged

    def step(self, steps: int | None = None) -> bool:
        n = 0
        while (
            (steps is None or n < steps)
            and not self.car.damaged
            and self.frames < self.max_frames
        ):
            self._tick()
            n += 1
        if not self.car.damaged and self.frames >= self.max_frames:
            self.car.retire("timeout")
        return self.car.damaged

    def _tick(self) -> None:
        self.traffic = self.generator.update(self.car.y)
        step_traffic(self.traffic, self.road)
        self.car.update(self.road.borders, self.traffic)
        self.car.check_stall(self.stall_frames)
        self.frames += 1

    def result(self) -> RoadResult:
        return RoadResult(
            seed=self.seed,
            distance=js_round(fitness_of(self.car, self.start_y)),
            outcome=self.car.retired_by or "crashed",
            frames=self.frames,
        )


def bench_seeds(base_seed: object, count: int = DEFAULT_ROADS) -> list[str]:
    base = str(base_seed).strip() or "1"
    return [f"{base}/bench-{i + 1}" for i in range(count)]


def run_road(brain: NeuralNetwork, seed: str, **options: object) -> RoadResult:
    run = BenchmarkRoad(brain, seed, **options)  # type: ignore[arg-type]
    run.step()
    return run.result()


def run_benchmark(
    brain: NeuralNetwork,
    base_seed: object,
    roads: int = DEFAULT_ROADS,
    **options: object,
) -> tuple[list[RoadResult], Summary]:
    results = []
    for seed in bench_seeds(base_seed, roads):
        result = run_road(brain, seed, **options)
        log.info("%s: %dpx (%s)", seed, result.distance, result.outcome)
        results.append(result)
    return results, summarize(results)


def summarize(results: list[RoadResult]) -> Summary:
    outcomes = {"crashed": 0, "stalled": 0, "timeout": 0}
    if not results:
        return Summary(0, 0, 0, 0, outcomes)
    for r in results:
        if r.outcome in outcomes:
            outcomes[r.outcome] += 1
    distances = [r.distance for r in results]
    return Summary(
        roads=len(results),
        mean=js_round(sum(distances) / len(distances)),
        worst=js_round(min(distances)),
        best=js_round(max(distances)),
        outcomes=outcomes,
    )
