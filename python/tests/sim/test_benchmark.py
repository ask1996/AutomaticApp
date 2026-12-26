import json
from pathlib import Path

import pytest

from sdcar.network import NeuralNetwork
from sdcar.sim.benchmark import (
    BenchmarkRoad,
    RoadResult,
    bench_seeds,
    js_round,
    run_benchmark,
    summarize,
)

FIXTURE = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "js_parity.json").read_text("utf-8")
)


@pytest.mark.parametrize("key", list(FIXTURE["benchmarks"]))
def test_same_distances_as_javascript(key):
    """The point of the whole sim package: same brain, same road, same score."""
    name, ramp = key.split("/")
    brain = NeuralNetwork.from_dict(FIXTURE["brains"][name])
    results, _ = run_benchmark(brain, "parity", roads=3, ramp_distance=float(ramp))
    got = [
        {
            "seed": r.seed,
            "distance": r.distance,
            "outcome": r.outcome,
            "frames": r.frames,
        }
        for r in results
    ]
    assert got == FIXTURE["benchmarks"][key]


def test_brain_is_not_modified():
    brain = NeuralNetwork.from_dict(FIXTURE["brains"]["forward"])
    before = brain.to_dict()
    run_benchmark(brain, "x", roads=1)
    assert brain.to_dict() == before


def test_step_can_be_split_up():
    brain = NeuralNetwork.from_dict(FIXTURE["brains"]["forward"])
    whole = BenchmarkRoad(brain, "split")
    whole.step()
    parts = BenchmarkRoad(brain, "split")
    while not parts.step(25):
        pass
    assert parts.result() == whole.result()


def test_time_limit_ends_the_road():
    brain = NeuralNetwork.from_dict(FIXTURE["brains"]["forward"])
    run = BenchmarkRoad(brain, "short", max_frames=20)
    assert run.step()
    assert run.result().outcome == "timeout"
    assert run.result().frames == 20


def test_summary():
    results = [
        RoadResult("a", 100, "crashed", 1),
        RoadResult("b", 301, "timeout", 1),
        RoadResult("c", 0, "stalled", 1),
    ]
    s = summarize(results)
    assert (s.roads, s.mean, s.worst, s.best) == (3, 134, 0, 301)
    assert s.outcomes == {"crashed": 1, "stalled": 1, "timeout": 1}
    assert summarize([]).roads == 0


def test_helpers():
    assert bench_seeds(" s ", 2) == ["s/bench-1", "s/bench-2"]
    assert js_round(2.5) == 3
    assert js_round(-2.5) == -2
