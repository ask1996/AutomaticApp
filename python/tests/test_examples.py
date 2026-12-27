"""The examples are code too: make sure they still run and still work."""

import importlib.util
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parents[1] / "examples"


def load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # dataclasses look the module up by name, so it has to be registered.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def plan_and_track():
    return load("plan_and_track")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_plan_and_track_reaches_the_goal_cleanly(plan_and_track, seed):
    report = plan_and_track.run(seed=seed)
    assert report.reached_goal
    assert report.collision_steps == 0
    # The filter has to beat the raw GPS it is fed, by a wide margin.
    assert report.estimate_rmse < 0.5 * report.gps_rmse
    assert report.driven_time < 1.2 * report.planned_time


def test_sweep_summary(plan_and_track):
    summary = plan_and_track.sweep(3)
    assert summary["runs"] == 3
    assert summary["touched_obstacle"] == 0
    assert summary["missed_goal"] == 0
