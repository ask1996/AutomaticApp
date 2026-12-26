"""Training settings, read from a JSON file.

JSON rather than TOML because ``tomllib`` only exists from Python 3.11 and
the package supports 3.10. Unknown keys are an error, so a typo in a config
file fails loudly instead of being silently ignored.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainConfig:
    generations: int = 30
    population: int = 60
    mutation_rate: float = 0.15
    adaptive_mutation: bool = True
    elite_fraction: float = 0.05
    tournament_size: int = 3
    layers: tuple[int, ...] = (5, 6, 4)
    course_seed: str = "1"
    new_road_each_generation: bool = True
    ramp_distance: float = 8000
    max_frames: int = 3600
    stall_frames: int = 300
    rng_seed: str = "train"
    workers: int = 1
    benchmark_roads: int = 10

    def __post_init__(self) -> None:
        if self.generations < 1:
            raise ValueError("generations must be at least 1")
        if self.population < 2:
            raise ValueError("population must be at least 2")
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate must be between 0 and 1")
        if not 0 <= self.elite_fraction < 1:
            raise ValueError("elite_fraction must be in [0, 1)")
        if self.tournament_size < 1:
            raise ValueError("tournament_size must be at least 1")
        if len(self.layers) < 2 or self.layers[0] != 5 or self.layers[-1] != 4:
            # The car has 5 rays and 4 controls; only hidden layers can change.
            raise ValueError("layers must start with 5 and end with 4")
        if self.workers < 1:
            raise ValueError("workers must be at least 1")

    @property
    def elite_count(self) -> int:
        return max(1, int(self.population * self.elite_fraction + 0.5))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(unknown)}")
        data = dict(data)
        if "layers" in data:
            data["layers"] = tuple(int(n) for n in data["layers"])
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path) -> TrainConfig:
        return cls.from_dict(json.loads(Path(path).read_text("utf-8")))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["layers"] = list(self.layers)
        return d
