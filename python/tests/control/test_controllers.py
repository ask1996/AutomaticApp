import math

import pytest

from sdcar.control.bicycle import KinematicBicycle, VehicleParams, VehicleState
from sdcar.control.path import Path
from sdcar.control.pid import PID
from sdcar.control.pure_pursuit import PurePursuit
from sdcar.control.stanley import Stanley

DT = 0.05


def s_curve():
    # Two bends, 15 m amplitude over 120 m: about a 25 m minimum radius.
    return Path([(x, 15 * math.sin(x / 120 * 2 * math.pi)) for x in range(0, 121)])


def drive(controller_factory, target_speed=8.0, start_offset=1.5, seconds=40):
    """Track the S-curve; return the worst cross-track error after settling."""
    path = s_curve()
    params = VehicleParams()
    car = KinematicBicycle(params, VehicleState(x=0, y=start_offset, yaw=0.3))
    steering = controller_factory(path, params.wheelbase)
    speed = PID(kp=1.0, ki=0.3, out_min=-params.max_decel, out_max=params.max_accel)
    worst = 0.0
    for _ in range(int(seconds / DT)):
        s = car.state
        accel = speed.update(target_speed, s.v, DT)
        car.step(DT, accel, steering.steer(s))
        proj = path.project(car.state.x, car.state.y)
        if proj.s > 15:
            worst = max(worst, abs(proj.cross_track))
        if proj.s >= path.length - 0.5:
            break
    return worst, proj.s


def test_pure_pursuit_tracks_the_s_curve():
    worst, reached = drive(lambda p, wb: PurePursuit(p, wheelbase=wb))
    assert reached > s_curve().length - 2
    assert worst < 0.6  # it cuts corners a bit, that is expected


def test_stanley_tracks_tighter_than_pure_pursuit():
    worst_pp, _ = drive(lambda p, wb: PurePursuit(p, wheelbase=wb))
    worst_st, reached = drive(lambda p, wb: Stanley(p, wheelbase=wb))
    assert reached > s_curve().length - 2
    assert worst_st < worst_pp


def test_pid_reaches_speed_without_big_overshoot():
    car = KinematicBicycle()
    pid = PID(kp=1.0, ki=0.3, out_min=-6, out_max=3)
    speeds = []
    for _ in range(int(20 / DT)):
        car.step(DT, pid.update(10, car.state.v, DT), 0)
        speeds.append(car.state.v)
    assert speeds[-1] == pytest.approx(10, abs=0.05)
    assert max(speeds) < 10.5


def test_anti_windup_limits_overshoot():
    """Saturated for a long time: the clamped integrator must not charge up."""

    def run(pid):
        v, peak = 0.0, 0.0
        for _ in range(int(30 / DT)):
            a = pid.update(20, v, DT)
            v += min(max(a, -1.0), 1.0) * DT  # the plant only gives +-1 m/s^2
            peak = max(peak, v)
        return peak

    clamped = run(PID(kp=1.0, ki=0.2, out_min=-1, out_max=1))
    # Same gains, but the controller does not know the plant saturates, so
    # its integral keeps charging during the 20 s climb.
    wound_up = run(PID(kp=1.0, ki=0.2))
    assert clamped < 20.5
    assert wound_up > 25


def test_derivative_on_measurement_ignores_setpoint_steps():
    pid = PID(kp=0, kd=1.0)
    pid.update(0, 5, DT)
    assert pid.update(100, 5, DT) == 0  # setpoint jumped, measurement did not


def test_pid_rejects_bad_settings():
    with pytest.raises(ValueError):
        PID(kp=1, out_min=1, out_max=0)
    with pytest.raises(ValueError):
        PID(kp=1).update(0, 0, 0)
