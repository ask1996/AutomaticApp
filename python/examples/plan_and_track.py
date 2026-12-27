"""Plan a route round two walls, then drive it with noisy sensors.

Everything in ``sdcar`` outside the browser port, working together:

    occupancy grid -> A* -> shortcut + smoothing -> speed profile
        -> pure pursuit (steering) + PID (speed) on a kinematic bicycle
        -> fed by an EKF that fuses noisy GPS with the IMU

The controllers never see the true state, only the filter's estimate,
which is how it works on a real car. Run it from the ``python`` folder:

    python examples/plan_and_track.py
    python examples/plan_and_track.py --seed 7 --gps-noise 3
    python examples/plan_and_track.py --sweep 100   # many noise seeds

The planner keeps 2.5 m between the path and the car's inflated outline.
That margin is there for localisation error: with 2 m GPS noise the
filter is still about 1 m off, and the controller adds its own. With a
1.5 m margin about half the seeds clipped a wall; with 2.5 m, a sweep of
seeds 1 to 100 had 3 runs touch a wall briefly and 1 stop just over 3 m
short of the goal. The sweep option is there so changes can be measured
the same way.

The numbers it prints are from a simulation with made-up noise levels.
They show the pieces fit together; they say nothing about how a real
vehicle would do.
"""

from __future__ import annotations

import argparse
import logging
import math
import random
from dataclasses import dataclass

from sdcar.control.bicycle import KinematicBicycle, VehicleParams, VehicleState
from sdcar.control.path import Path
from sdcar.control.pid import PID
from sdcar.control.pure_pursuit import PurePursuit
from sdcar.fusion.ekf import GpsImuEKF
from sdcar.planning.astar import astar
from sdcar.planning.grid import OccupancyGrid
from sdcar.planning.smoothing import resample, shortcut, smooth
from sdcar.planning.speed_profile import speed_profile, travel_time

log = logging.getLogger("plan_and_track")

DT = 0.05  # control loop, 20 Hz
GPS_EVERY = 4  # GPS at 5 Hz


@dataclass(frozen=True)
class Report:
    planned_length: float
    planned_time: float
    driven_time: float
    reached_goal: bool
    stop_distance: float  # how far from the goal the car came to rest
    max_cross_track: float
    mean_cross_track: float
    estimate_rmse: float
    gps_rmse: float
    gps_rejected: int
    collision_steps: int  # control steps with the car overlapping an obstacle


def build_world() -> OccupancyGrid:
    """60 x 40 m yard at 0.5 m cells with two staggered walls."""
    grid = OccupancyGrid.empty(80, 120, resolution=0.5)
    grid.add_rect(18, 0, 21, 26)
    grid.add_rect(38, 14, 41, 40)
    return grid


def plan(grid: OccupancyGrid, start: tuple[float, float], goal: tuple[float, float]):
    params = VehicleParams()
    car_radius = params.width / 2 + 0.3
    planning_grid = grid.inflate(car_radius + 2.5)
    safety_grid = grid.inflate(car_radius)
    result = astar(
        planning_grid, planning_grid.to_cell(*start), planning_grid.to_cell(*goal)
    )
    if not result.found:
        raise SystemExit("no path between start and goal")
    cells = [planning_grid.to_world(c) for c in result.cells]
    log.info(
        "A*: %d cells, %.1f m, %d expanded", len(cells), result.cost, result.expanded
    )
    corners = shortcut(planning_grid, cells)
    smoothed = smooth(resample(corners, 0.5), safety_grid)
    path = Path(smoothed)
    speeds = speed_profile(
        path.s,
        path.curvature(),
        max_speed=10.0,
        max_lateral_accel=2.5,
        max_accel=1.5,
        max_decel=3.0,
    )
    log.info(
        "smoothed: %d points, %.1f m, top speed %.1f m/s",
        len(path),
        path.length,
        max(speeds),
    )
    return path, speeds, safety_grid


def drive(
    path: Path,
    speeds: list[float],
    safety_grid: OccupancyGrid,
    seed: int,
    gps_noise: float,
) -> Report:
    rng = random.Random(seed)
    params = VehicleParams()
    start = path.points[0]
    yaw0 = path.heading_at(0)
    car = KinematicBicycle(params, VehicleState(x=start.x, y=start.y, yaw=yaw0))
    ekf = GpsImuEKF(x=[start.x, start.y, yaw0, 0.0], gps_std=gps_noise)
    # The steering controller only needs a heading and position; handing it
    # the estimate instead of the truth is the whole point of the exercise.
    steering = PurePursuit(path, wheelbase=params.wheelbase, k=0.3, min_lookahead=2.0)
    throttle = PID(kp=1.2, ki=0.3, out_min=-params.max_decel, out_max=params.max_accel)

    cross, est_err, gps_err = [], [], []
    collisions = 0
    goal = path.points[-1]
    t = 0.0
    reached = False
    for step in range(int(120 / DT)):
        est = VehicleState(x=ekf.x[0], y=ekf.x[1], yaw=ekf.x[2], v=ekf.x[3])
        s_here = path.project(est.x, est.y).s
        target = _interp(path.s, speeds, s_here + 1.0)
        if s_here > path.length - 3:
            target = 0.0
        accel = throttle.update(target, est.v, DT)
        before = car.state
        truth = car.step(DT, accel, steering.steer(est))
        t += DT

        # What the sensors report: the real motion plus noise.
        measured_accel = (truth.v - before.v) / DT + rng.gauss(0, 0.2)
        yaw_rate = math.remainder(truth.yaw - before.yaw, 2 * math.pi) / DT
        ekf.predict(DT, measured_accel, yaw_rate + rng.gauss(0, 0.01))
        if step % GPS_EVERY == 0:
            z = (truth.x + rng.gauss(0, gps_noise), truth.y + rng.gauss(0, gps_noise))
            if rng.random() < 0.02:
                z = (z[0] + rng.uniform(-30, 30), z[1] + rng.uniform(-30, 30))
            ekf.update_gps(z)
            gps_err.append(math.dist(z, (truth.x, truth.y)))

        proj = path.project(truth.x, truth.y)
        if proj.s < path.length - 0.1:  # past the end it is overshoot, not drift
            cross.append(abs(proj.cross_track))
        if not safety_grid.is_free(safety_grid.to_cell(truth.x, truth.y)):
            collisions += 1
        est_err.append(math.dist(ekf.x[:2], (truth.x, truth.y)))
        # Done once the car has stopped in the last few metres. Within 3 m
        # of the goal counts as arriving: GPS alone is only good to a few
        # metres, so the filter cannot place the car much better than that.
        if s_here > path.length - 3 and truth.v < 0.1:
            reached = math.dist((truth.x, truth.y), goal) < 3.0
            break

    return Report(
        planned_length=path.length,
        planned_time=travel_time(path.s, speeds),
        driven_time=t,
        reached_goal=reached,
        stop_distance=math.dist((car.state.x, car.state.y), goal),
        max_cross_track=max(cross),
        mean_cross_track=sum(cross) / len(cross),
        estimate_rmse=_rms(est_err),
        gps_rmse=_rms(gps_err),
        gps_rejected=ekf.rejected,
        collision_steps=collisions,
    )


def _interp(xs: list[float], ys: list[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + (ys[i] - ys[i - 1]) * t
    return ys[-1]


def _rms(values: list[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values))


def run(seed: int = 1, gps_noise: float = 2.0) -> Report:
    grid = build_world()
    path, speeds, safety_grid = plan(grid, start=(4, 4), goal=(56, 36))
    return drive(path, speeds, safety_grid, seed, gps_noise)


def sweep(seeds: int, gps_noise: float = 2.0) -> dict[str, float]:
    """Run seeds 1..N on the same plan and count the bad outcomes."""
    grid = build_world()
    path, speeds, safety_grid = plan(grid, start=(4, 4), goal=(56, 36))
    reports = [
        drive(path, speeds, safety_grid, s, gps_noise) for s in range(1, seeds + 1)
    ]
    return {
        "runs": len(reports),
        "touched_obstacle": sum(r.collision_steps > 0 for r in reports),
        "missed_goal": sum(not r.reached_goal for r in reports),
        "worst_cross_track": max(r.max_cross_track for r in reports),
        "mean_filter_rmse": sum(r.estimate_rmse for r in reports) / len(reports),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gps-noise", type=float, default=2.0, help="GPS std dev, m")
    parser.add_argument("--sweep", type=int, help="run seeds 1..N and summarise")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.sweep:
        logging.getLogger().setLevel(logging.WARNING)
        for key, value in sweep(args.sweep, args.gps_noise).items():
            print(
                f"{key:<18} {value:.2f}"
                if isinstance(value, float)
                else f"{key:<18} {value}"
            )
        return
    r = run(args.seed, args.gps_noise)
    print(
        f"path {r.planned_length:.1f} m, planned {r.planned_time:.1f} s, "
        f"driven {r.driven_time:.1f} s"
    )
    verdict = "yes" if r.reached_goal else "no"
    print(f"reached goal: {verdict} (stopped {r.stop_distance:.1f} m from it)")
    print(
        f"cross-track error: max {r.max_cross_track:.2f} m, "
        f"mean {r.mean_cross_track:.2f} m"
    )
    print(f"steps touching an obstacle: {r.collision_steps}")
    print(
        f"position error: raw GPS {r.gps_rmse:.2f} m RMS (jumps included), "
        f"filter {r.estimate_rmse:.2f} m RMS, "
        f"{r.gps_rejected} GPS fixes rejected"
    )


if __name__ == "__main__":
    main()
