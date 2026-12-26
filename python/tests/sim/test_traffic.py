import json
from pathlib import Path

import pytest

from sdcar.sim.rng import create_rng
from sdcar.sim.road import Road
from sdcar.sim.traffic import TrafficGenerator, step_traffic

FIXTURE = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "js_parity.json").read_text("utf-8")
)


@pytest.mark.parametrize("key", list(FIXTURE["traffic"]))
def test_same_rows_as_javascript(key):
    seed, ramp = key.split("/")
    gen = TrafficGenerator(
        Road.default(), create_rng(seed), first_row_y=-100, ramp_distance=float(ramp)
    )
    gen.update(-20000)
    got = [{"lane": c.lane, "row": c.row, "y": c.y} for c in gen.cars]
    assert got == FIXTURE["traffic"][key]


def test_every_row_leaves_a_lane_free():
    road = Road.default()
    gen = TrafficGenerator(road, create_rng("free"), ramp_distance=2000)
    gen.update(-50000)
    rows: dict[int, set[int]] = {}
    for car in gen.cars:
        rows.setdefault(car.row, set()).add(car.lane)
    assert rows
    assert all(1 <= len(lanes) < road.lane_count for lanes in rows.values())


def test_ramp_makes_rows_denser_and_fuller():
    road = Road.default()
    gen = TrafficGenerator(road, create_rng("ramp"), ramp_distance=4000)
    assert gen.difficulty_at(-100) == 0
    assert gen.difficulty_at(-4100) == 1
    assert gen.difficulty_at(-99999) == 1
    gen.update(-30000)
    late = [c for c in gen.cars if c.y < -5000]
    by_row: dict[int, int] = {}
    for car in late:
        by_row[car.row] = by_row.get(car.row, 0) + 1
    # Fully ramped rows always block the maximum number of lanes.
    assert set(by_row.values()) == {2}


def test_rows_behind_everyone_are_dropped():
    road = Road.default()
    gen = TrafficGenerator(road, create_rng("drop"))
    gen.update(0)
    count = len(gen.cars)
    gen.update(-3000)
    assert all(c.y <= -3000 + gen.despawn_behind for c in gen.cars)
    assert gen.rows > 0 and count > 0


def test_traffic_moves_forward():
    road = Road.default()
    gen = TrafficGenerator(road, create_rng("move"))
    cars = gen.update(0)
    ys = [c.y for c in cars]
    step_traffic(cars, road)
    assert all(c.y < y for c, y in zip(cars, ys, strict=True))


@pytest.mark.parametrize(
    "kwargs",
    [{"max_blocked": 3}, {"max_blocked": 0}, {"ramp_distance": -1}, {"min_gap": 10}],
)
def test_rejects_impossible_settings(kwargs):
    with pytest.raises(ValueError):
        TrafficGenerator(Road.default(), create_rng("x"), **kwargs)


def test_seed_for_rotation():
    assert TrafficGenerator.seed_for(" road ", 4, rotate=False) == "road"
    assert TrafficGenerator.seed_for("road", 4, rotate=True) == "road#4"
    assert TrafficGenerator.seed_for("", 4, rotate=False) == "1"
