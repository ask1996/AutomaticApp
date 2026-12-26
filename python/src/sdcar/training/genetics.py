"""Genetic algorithm over car brains, port of ``src/core/genetics.js``.

One generation produces ``Entry(brain, fitness)`` for every car.
:func:`next_generation` turns those into the brains of the next one:

1. Elitism: the best ``elite_count`` brains are copied unchanged, so the
   best result so far can never get worse.
2. Selection: every other child gets two parents by tournament (the
   fittest of a few random picks). Good brains win more often, but weak
   ones still get a look in, which keeps the population varied.
3. Crossover: each gene comes from one parent or the other at random.
4. Mutation: the child is nudged with ``NeuralNetwork.mutate``.

Every random draw goes through ``rng`` in the same order as the JS code, so
a seeded run gives the same brains in both languages.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from ..network import NeuralNetwork
from ..sim.rng import Rng


@dataclass
class Entry:
    brain: NeuralNetwork
    fitness: float


def genes(brain: NeuralNetwork) -> list[float]:
    """All biases and weights, level by level, as one flat list."""
    out: list[float] = []
    for level in brain.levels:
        out.extend(level.biases)
        for row in level.weights:
            out.extend(row)
    return out


def rank(entries: Sequence[Entry]) -> list[Entry]:
    """Fittest first. Python's sort is stable, so ties keep their order."""
    return sorted(entries, key=lambda e: -e.fitness)


def tournament(entries: Sequence[Entry], size: int, rng: Rng) -> Entry:
    """The fittest of ``size`` random picks (with replacement)."""
    best: Entry | None = None
    for _ in range(size):
        pick = entries[int(rng() * len(entries))]
        if best is None or pick.fitness > best.fitness:
            best = pick
    assert best is not None
    return best


def same_shape(a: NeuralNetwork, b: NeuralNetwork) -> bool:
    if len(a.levels) != len(b.levels):
        return False
    for la, lb in zip(a.levels, b.levels, strict=True):
        if len(la.biases) != len(lb.biases) or len(la.weights) != len(lb.weights):
            return False
        if any(
            len(ra) != len(rb) for ra, rb in zip(la.weights, lb.weights, strict=True)
        ):
            return False
    return True


def crossover(a: NeuralNetwork, b: NeuralNetwork, rng: Rng) -> NeuralNetwork:
    """Uniform crossover. Neither parent is changed."""
    if not same_shape(a, b):
        raise ValueError("cannot cross brains with different layer sizes")
    child = a.clone()
    for level, other in zip(child.levels, b.levels, strict=True):
        for i in range(len(level.biases)):
            if rng() < 0.5:
                level.biases[i] = other.biases[i]
        for i, row in enumerate(level.weights):
            for j in range(len(row)):
                if rng() < 0.5:
                    row[j] = other.weights[i][j]
    return child


def next_generation(
    entries: Sequence[Entry],
    *,
    count: int | None = None,
    elite_count: int = 1,
    mutation_rate: float = 0.1,
    tournament_size: int = 3,
    rng: Rng | None = None,
) -> list[NeuralNetwork]:
    if not entries:
        raise ValueError("next_generation needs at least one entry")
    rng = rng or random.random
    count = len(entries) if count is None else count
    ranked = rank(entries)
    brains = [e.brain.clone() for e in ranked[: min(elite_count, count)]]
    while len(brains) < count:
        mother = tournament(ranked, tournament_size, rng)
        father = tournament(ranked, tournament_size, rng)
        child = crossover(mother.brain, father.brain, rng)
        child.mutate(mutation_rate, rng)
        brains.append(child)
    return brains


def stagnation(distances: Sequence[float]) -> int:
    """Generations since the best distance last went up (0 = just improved)."""
    best = -math.inf
    since = 0
    for d in distances:
        if d > best:
            best, since = d, 0
        else:
            since += 1
    return since


def adaptive_mutation_rate(
    base: float,
    stagnant: int,
    *,
    patience: int = 3,
    step: float = 0.05,
    maximum: float = 0.5,
) -> float:
    """Raise the mutation rate while training is stuck, never below ``base``."""
    if stagnant < patience:
        return base
    boosted = base + step * (stagnant - patience + 1)
    return max(base, min(maximum, boosted))


def diversity(
    brains: Sequence[NeuralNetwork], *, samples: int = 200, rng: Rng | None = None
) -> float:
    """Mean RMS gene difference between random pairs of brains.

    0 means the sampled pairs are identical. Two independent random brains
    (genes uniform in [-1, 1]) score about 0.82. A value sliding towards 0
    is the sign the population has collapsed onto one solution.
    """
    if len(brains) < 2:
        return 0.0
    rng = rng or random.random
    vectors = [genes(b) for b in brains]
    total = 0.0
    for _ in range(samples):
        i = int(rng() * len(vectors))
        j = int(rng() * (len(vectors) - 1))
        if j >= i:
            j += 1
        a, b = vectors[i], vectors[j]
        total += math.sqrt(
            sum((x - y) ** 2 for x, y in zip(a, b, strict=True)) / len(a)
        )
    return total / samples
