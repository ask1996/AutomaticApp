import json
from pathlib import Path

import pytest

from sdcar.network import NeuralNetwork
from sdcar.sim.rng import create_rng
from sdcar.training.genetics import (
    Entry,
    adaptive_mutation_rate,
    crossover,
    diversity,
    genes,
    next_generation,
    rank,
    stagnation,
)

FIXTURE = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "js_genetics.json").read_text("utf-8")
)


def entries():
    return [
        Entry(NeuralNetwork.from_dict(e["brain"]), e["fitness"])
        for e in FIXTURE["entries"]
    ]


def test_breeding_matches_javascript():
    children = next_generation(
        entries(),
        count=10,
        elite_count=2,
        mutation_rate=0.2,
        tournament_size=3,
        rng=create_rng("breed"),
    )
    got = [genes(c) for c in children]
    want = [genes(NeuralNetwork.from_dict(c)) for c in FIXTURE["children"]]
    assert got == want


def test_diversity_matches_javascript():
    brains = [e.brain for e in entries()]
    got = diversity(brains, samples=50, rng=create_rng("diversity"))
    assert got == pytest.approx(FIXTURE["diversity"], rel=1e-12)


def test_rank_is_stable_on_ties():
    ranked = rank(entries())
    fitness = [e.fitness for e in ranked]
    assert fitness == sorted(fitness, reverse=True)
    # The two 300s were 3rd and 6th, so they stay in that order.
    original = entries()
    assert genes(ranked[0].brain) == genes(original[2].brain)
    assert genes(ranked[1].brain) == genes(original[5].brain)


def test_elites_are_unchanged_copies():
    pop = entries()
    kids = next_generation(pop, elite_count=2, rng=create_rng("e"))
    assert genes(kids[0]) == genes(pop[2].brain)
    kids[0].levels[0].biases[0] = 99
    assert pop[2].brain.levels[0].biases[0] != 99


def test_crossover_takes_every_gene_from_a_parent():
    a = NeuralNetwork.random([3, 2], create_rng("a"))
    b = NeuralNetwork.random([3, 2], create_rng("b"))
    child = crossover(a, b, create_rng("c"))
    for g, ga, gb in zip(genes(child), genes(a), genes(b), strict=True):
        assert g in (ga, gb)


def test_crossover_rejects_other_shapes():
    with pytest.raises(ValueError):
        crossover(
            NeuralNetwork.random([3, 2]), NeuralNetwork.random([4, 2]), create_rng("x")
        )


def test_stagnation_and_adaptive_rate():
    assert stagnation([]) == 0
    assert stagnation([10, 20, 20, 15]) == 2
    assert adaptive_mutation_rate(0.1, 2) == 0.1
    assert adaptive_mutation_rate(0.1, 3) == pytest.approx(0.15)
    assert adaptive_mutation_rate(0.1, 50) == 0.5
    assert adaptive_mutation_rate(0.7, 50) == 0.7


def test_identical_population_has_no_diversity():
    brain = NeuralNetwork.random([5, 6, 4], create_rng("same"))
    assert diversity([brain, brain.clone()], rng=create_rng("d")) == 0
    assert diversity([brain]) == 0
