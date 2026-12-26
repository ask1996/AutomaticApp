import math

import pytest

from sdcar.geometry import Point
from sdcar.sim.car import Car, ControlType
from sdcar.sim.road import Road


def dummy(x=100.0, y=0.0, **kw):
    return Car(x, y, control_type=ControlType.DUMMY, **kw)


def test_road_lane_centres_and_clamping():
    road = Road.default()
    assert [road.lane_center(i) for i in range(3)] == [40, 100, 160]
    assert road.lane_center(-5) == 40
    assert road.lane_center(99) == 160


def test_road_rejects_bad_sizes():
    with pytest.raises(ValueError):
        Road(0, 100, lane_count=0)
    with pytest.raises(ValueError):
        Road(0, -1)


def test_top_speed_is_max_minus_friction():
    car = dummy()
    for _ in range(100):
        car.update([], [])
    # Friction comes after the clamp in car.js, so the car settles 0.05
    # below max_speed. The parity tests depend on keeping that quirk.
    assert car.speed == pytest.approx(2.95)


def test_dummy_drives_straight_up():
    car = dummy(y=0)
    for _ in range(10):
        car.update([], [])
    assert car.x == pytest.approx(100)
    assert car.y < 0
    assert car.best_y == car.y


def test_steering_only_turns_a_moving_car():
    car = Car(0, 0, control_type=ControlType.MANUAL)
    car.controls.left = True
    car.update([], [])
    assert car.angle == 0
    car.controls.forward = True
    car.update([], [])
    assert car.angle == pytest.approx(0.03)


def test_reversing_flips_the_steering():
    car = Car(0, 0, control_type=ControlType.MANUAL)
    car.controls.reverse = True
    car.controls.left = True
    for _ in range(5):
        car.update([], [])
    assert car.speed < 0
    assert car.angle < 0


def test_polygon_is_the_rotated_rectangle():
    car = Car(0, 0, 30, 50, ControlType.DUMMY)
    xs = sorted(round(p.x, 9) for p in car.polygon)
    ys = sorted(round(p.y, 9) for p in car.polygon)
    assert xs == [-15, -15, 15, 15]
    assert ys == [-25, -25, 25, 25]

    car.angle = math.pi / 2
    car._refresh_shape()
    xs = sorted(round(p.x, 9) for p in car.polygon)
    assert xs == [-25, -25, 25, 25]


def test_hitting_the_border_damages_the_car():
    road = Road.default()
    car = Car(road.left + 16, 0, control_type=ControlType.MANUAL)
    car.angle = 0.5  # pointing left, into the border
    car.controls.forward = True
    for _ in range(30):
        car.update(road.borders, [])
        if car.damaged:
            break
    assert car.damaged
    assert car.retired_by is None  # a crash, not a retirement


def test_hitting_traffic_damages_the_car():
    ahead = dummy(y=-60)
    ahead.speed = 0
    ahead.controls.forward = False
    car = Car(100, 0, control_type=ControlType.MANUAL)
    car.controls.forward = True
    for _ in range(40):
        car.update([], [ahead])
    assert car.damaged


def test_stall_retires_a_parked_car():
    car = Car(0, 0, control_type=ControlType.MANUAL)
    for _ in range(299):
        car.update([], [])
    assert not car.check_stall(300)
    car.update([], [])
    assert car.check_stall(300)
    assert car.stalled and car.damaged


def test_damaged_car_stops_moving_and_sensing():
    car = Car(0, 0)
    car.retire("timeout")
    before = (car.x, car.y)
    car.update([(Point(-10, -500), Point(-10, 500))], [])
    assert (car.x, car.y) == before
    assert car.sensor is not None and car.sensor.readings == []
