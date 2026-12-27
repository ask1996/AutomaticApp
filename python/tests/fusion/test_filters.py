import math
import random
import statistics

import pytest

from sdcar.fusion.ekf import GpsImuEKF
from sdcar.fusion.kalman import constant_velocity

DT = 0.1


def rmse(errors):
    return math.sqrt(statistics.fmean(e * e for e in errors))


def test_kalman_beats_raw_measurements_on_a_straight_line():
    rng = random.Random(1)
    kf = constant_velocity(DT, accel_std=0.2, meas_std=3.0)
    raw, filtered = [], []
    for step in range(600):
        t = step * DT
        true = (5 * t, 2 * t)
        z = (true[0] + rng.gauss(0, 3), true[1] + rng.gauss(0, 3))
        kf.predict()
        kf.update(z)
        if step > 100:  # let it settle first
            raw.append(math.dist(z, true))
            filtered.append(math.dist(kf.x[:2], true))
    assert rmse(filtered) < 0.35 * rmse(raw)
    assert kf.x[2] == pytest.approx(5, abs=0.3)
    assert kf.x[3] == pytest.approx(2, abs=0.3)


def test_kalman_nis_is_consistent():
    """With the true noise levels the mean NIS should be close to 2 (2-D fixes)."""
    rng = random.Random(2)
    kf = constant_velocity(DT, accel_std=0.5, meas_std=1.0)
    vx = vy = 0.0
    px = py = 0.0
    nis = []
    for step in range(3000):
        ax, ay = rng.gauss(0, 0.5), rng.gauss(0, 0.5)
        px += vx * DT + ax * DT * DT / 2
        py += vy * DT + ay * DT * DT / 2
        vx += ax * DT
        vy += ay * DT
        kf.predict()
        value = kf.update((px + rng.gauss(0, 1), py + rng.gauss(0, 1)))
        if step > 50:
            nis.append(value)
    assert 1.8 < statistics.fmean(nis) < 2.2


def simulate_circle(ekf, rng, glitch_every=None, steps=900):
    """Drive a 30 m circle at 8 m/s; GPS at 5 Hz, IMU at 10 Hz."""
    v, radius = 8.0, 30.0
    yaw_rate = v / radius
    x, y, yaw = 0.0, -radius, 0.0
    raw, est = [], []
    for step in range(steps):
        x += v * math.cos(yaw) * DT
        y += v * math.sin(yaw) * DT
        yaw += yaw_rate * DT
        ekf.predict(DT, rng.gauss(0, 0.3), yaw_rate + rng.gauss(0, 0.01))
        if step % 2 == 0:
            z = [x + rng.gauss(0, 2), y + rng.gauss(0, 2)]
            if glitch_every and step % glitch_every == 0:
                z[0] += 40  # a multipath jump
            ekf.update_gps(z)
            if step > 100:
                raw.append(math.dist(z, (x, y)))
                est.append(math.dist(ekf.x[:2], (x, y)))
    return raw, est


def test_ekf_tracks_a_turning_car():
    ekf = GpsImuEKF(x=[0, -30, 0, 8])
    raw, est = simulate_circle(ekf, random.Random(3))
    assert rmse(est) < 0.5 * rmse(raw)
    assert ekf.x[3] == pytest.approx(8, abs=0.5)


def test_ekf_gate_throws_out_gps_jumps():
    rng_seed = 4
    gated = GpsImuEKF(x=[0, -30, 0, 8])
    _, est_gated = simulate_circle(gated, random.Random(rng_seed), glitch_every=20)
    open_door = GpsImuEKF(x=[0, -30, 0, 8], gate=None)
    _, est_open = simulate_circle(open_door, random.Random(rng_seed), glitch_every=20)
    assert gated.rejected >= 40
    assert rmse(est_gated) < 0.5 * rmse(est_open)


def test_covariance_stays_symmetric_and_positive():
    ekf = GpsImuEKF(x=[0, -30, 0, 8])
    simulate_circle(ekf, random.Random(5), steps=300)
    p = ekf.P
    for i in range(4):
        assert p[i][i] > 0
        for j in range(4):
            assert p[i][j] == pytest.approx(p[j][i])
