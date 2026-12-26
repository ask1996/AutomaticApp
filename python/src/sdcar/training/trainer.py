"""Headless training loop: the browser's auto-evolve, without the browser.

Each generation every brain drives the generation's road, gets a fitness
(the furthest point it reached), and :func:`next_generation` breeds the
next population from those.

Traffic never reacts to the AI cars, so each car can drive the road on its
own. That is what lets a generation be spread over several processes with
``workers > 1``: a car's score does not depend on which other cars ran
with it.
"""

from __future__ import annotations

import csv
import json
import logging
import statistics
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ..network import NeuralNetwork
from ..sim.benchmark import BenchmarkRoad, Summary, fitness_of, run_benchmark
from ..sim.rng import create_rng
from ..sim.traffic import TrafficGenerator
from .config import TrainConfig
from .genetics import (
    Entry,
    adaptive_mutation_rate,
    diversity,
    next_generation,
    stagnation,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenerationStats:
    generation: int
    seed: str
    best: float
    mean: float
    median: float
    crashed: int
    stalled: int
    timeout: int
    mutation_rate: float
    diversity: float
    seconds: float


def _drive(job: tuple[dict, str, TrainConfig]) -> tuple[float, str]:
    """Drive one brain on one road. Top level so worker processes can pickle it."""
    brain_dict, seed, config = job
    run = BenchmarkRoad(
        NeuralNetwork.from_dict(brain_dict),
        seed,
        max_frames=config.max_frames,
        stall_frames=config.stall_frames,
        ramp_distance=config.ramp_distance,
    )
    run.step()
    return fitness_of(run.car, run.start_y), run.car.retired_by or "crashed"


class Trainer:
    def __init__(
        self,
        config: TrainConfig,
        *,
        start_brain: NeuralNetwork | None = None,
        on_generation: Callable[[GenerationStats], None] | None = None,
    ) -> None:
        self.config = config
        self.rng = create_rng(config.rng_seed)
        self.on_generation = on_generation
        self.history: list[GenerationStats] = []
        self.best_brain: NeuralNetwork | None = None
        self.best_fitness = -1.0
        self.generation = 0
        if start_brain is not None:
            # Like the browser: start from a saved brain, mutated copies of it.
            self.population = [start_brain.clone()]
            while len(self.population) < config.population:
                child = start_brain.clone()
                child.mutate(config.mutation_rate, self.rng)
                self.population.append(child)
        else:
            self.population = [
                NeuralNetwork.random(list(config.layers), self.rng)
                for _ in range(config.population)
            ]

    def road_seed(self) -> str:
        return TrafficGenerator.seed_for(
            self.config.course_seed,
            self.generation + 1,
            self.config.new_road_each_generation,
        )

    def evaluate(self, pool: ProcessPoolExecutor | None) -> list[tuple[float, str]]:
        seed = self.road_seed()
        jobs = [(b.to_dict(), seed, self.config) for b in self.population]
        if pool is None:
            return [_drive(job) for job in jobs]
        return list(pool.map(_drive, jobs, chunksize=4))

    def step(self, pool: ProcessPoolExecutor | None = None) -> GenerationStats:
        """Run one generation and breed the next one."""
        started = time.perf_counter()
        scores = self.evaluate(pool)
        fitness = [f for f, _ in scores]
        outcomes = [o for _, o in scores]
        entries = [Entry(b, f) for b, f in zip(self.population, fitness, strict=True)]

        best = max(entries, key=lambda e: e.fitness)
        if best.fitness > self.best_fitness:
            self.best_fitness = best.fitness
            self.best_brain = best.brain.clone()

        rate = self.config.mutation_rate
        if self.config.adaptive_mutation:
            stuck = stagnation([s.best for s in self.history] + [best.fitness])
            rate = adaptive_mutation_rate(rate, stuck)

        stats = GenerationStats(
            generation=self.generation + 1,
            seed=self.road_seed(),
            best=best.fitness,
            mean=statistics.fmean(fitness),
            median=statistics.median(fitness),
            crashed=outcomes.count("crashed"),
            stalled=outcomes.count("stalled"),
            timeout=outcomes.count("timeout"),
            mutation_rate=rate,
            diversity=diversity(self.population, samples=100, rng=self.rng),
            seconds=time.perf_counter() - started,
        )
        self.history.append(stats)
        log.info(
            "gen %d  best %.0f  mean %.0f  rate %.2f  div %.2f  (%.1fs)",
            stats.generation,
            stats.best,
            stats.mean,
            stats.mutation_rate,
            stats.diversity,
            stats.seconds,
        )
        if self.on_generation:
            self.on_generation(stats)

        self.population = next_generation(
            entries,
            count=self.config.population,
            elite_count=self.config.elite_count,
            mutation_rate=rate,
            tournament_size=self.config.tournament_size,
            rng=self.rng,
        )
        self.generation += 1
        return stats

    def run(self) -> list[GenerationStats]:
        if self.config.workers == 1:
            for _ in range(self.config.generations):
                self.step()
        else:
            with ProcessPoolExecutor(max_workers=self.config.workers) as pool:
                for _ in range(self.config.generations):
                    self.step(pool)
        return self.history

    def benchmark(self) -> Summary:
        """Score the best brain on roads it never trained on."""
        if self.best_brain is None:
            raise RuntimeError("train for at least one generation first")
        _, summary = run_benchmark(
            self.best_brain,
            self.config.course_seed,
            roads=self.config.benchmark_roads,
            max_frames=self.config.max_frames,
            stall_frames=self.config.stall_frames,
            ramp_distance=self.config.ramp_distance,
        )
        return summary

    def save(self, out_dir: str | Path) -> Path:
        """Write best_brain.json (loads in the browser), history.csv, config.json."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if self.best_brain is not None:
            (out / "best_brain.json").write_text(
                json.dumps(self.best_brain.to_dict()), "utf-8"
            )
        (out / "config.json").write_text(
            json.dumps(self.config.to_dict(), indent=2) + "\n", "utf-8"
        )
        with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
            names = list(GenerationStats.__dataclass_fields__)
            writer = csv.writer(f)
            writer.writerow(names)
            for s in self.history:
                writer.writerow(getattr(s, n) for n in names)
        return out
