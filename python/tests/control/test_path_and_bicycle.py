import math

import pytest

from sdcar.control.bicycle import KinematicBicycle, VehicleParams, VehicleState
from sdcar.control.path import Path, wrap_angle


def circle(radius, n=200):
    return [
        (radius * math.cos(2 * math.pi * i / n), radius * math.sin(2 * math.pi * i / n))
        for i in range(n + 1)
    ]


def test_path_length_and_lookup():
    path = Path([(0, 0), (3, 0), (3, 4)])
    assert path.length == 7
    assert path.point_at(5) == (3, 2)
    assert path.point_at(-1) == (0, 0)
    assert path.point_at(99) == (3, 4)
    assert path.heading_at(1) == 0
    assert path.heading_at(4) == pytest.approx(math.pi / 2)


def test_projection_sign_and_distance():
    path = Path([(0, 0), (10, 0)])
    left = path.project(4, 2)
    right = path.project(4, -2)
    assert left.s == pytest.approx(4)
    assert left.cross_track == pytest.approx(2)
    assert right.cross_track == pytest.approx(-2)
    beyond = path.project(15, 0)
    assert beyond.s == pytest.approx(10)


def test_duplicate_points_are_dropped():
    path = Path([(0, 0), (0, 0), (1, 0)])
    assert len(path) == 2
    with pytest.raises(ValueError):
        Path([(1, 1), (1, 1)])


def test_curvature_of_a_circle():
    k = Path(circle(20)).curvature()
    assert all(v == pytest.approx(1 / 20, rel=1e-3) for v in k)
    k_cw = Path(list(reversed(circle(20)))).curvature()
    assert all(v == pytest.approx(-1 / 20, rel=1e-3) for v in k_cw)


@pytest.mark.parametrize("angle", [0, 3, -3, 7, math.pi, -math.pi, 100])
def test_wrap_angle(angle):
    w = wrap_angle(angle)
    assert -math.pi < w <= math.pi
    assert math.cos(w) == pytest.approx(math.cos(angle))
    assert math.sin(w) == pytest.approx(math.sin(angle))


def test_bicycle_drives_its_turning_circle():
    params = VehicleParams(max_steer_rate=100)
    steer = math.radians(10)
    car = KinematicBicycle(params, VehicleState(v=5, steer=steer))
    radius = KinematicBicycle.turning_radius(params, steer)
    xs, ys = [], []
    for _ in range(400):
        s = car.step(0.05, 0, steer)
        xs.append(s.x)
        ys.append(s.y)
    # Circle centre is `radius` to the left of the start point.
    dists = [math.hypot(x, y - radius) for x, y in zip(xs, ys, strict=True)]
    assert max(abs(d - radius) for d in dists) < 1e-6


def test_bicycle_respects_limits():
    params = VehicleParams()
    car = KinematicBicycle(params)
    s = car.step(0.1, accel=100, steer=1.5)
    assert s.v == pytest.approx(params.max_accel * 0.1)
    assert s.steer == pytest.approx(params.max_steer_rate * 0.1)
    for _ in range(100):
        s = car.step(0.1, accel=0, steer=1.5)
    assert s.steer == pytest.approx(params.max_steer)
    for _ in range(100):
        s = car.step(0.1, accel=-100, steer=0)
    assert s.v == 0  # brakes to a stop, never reverses


def test_bad_inputs():
    with pytest.raises(ValueError):
        VehicleParams(wheelbase=0)
    with pytest.raises(ValueError):
        KinematicBicycle().step(0, 0, 0)
