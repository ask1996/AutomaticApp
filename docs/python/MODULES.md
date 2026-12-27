# Python modules

A short tour of each part of the `sdcar` package: what it is, why it is
here, how it works, a small example, where the same idea is used on real
vehicles, and what it does not do. Code lives under `python/src/sdcar/`.

Everything here runs in simulation. Numbers from it describe the
simulation, not how a real car would behave.

---

## `sim`: the browser simulator, headless

- **What:** a port of the car physics, road, endless traffic and benchmark
  from `src/core/*.js`.
- **Why:** training in a browser tab is slow and cannot run in CI. With the
  same simulator in Python, training and benchmarks run in a terminal, and
  later phases (Gymnasium, RL) have something to wrap.
- **How:** every formula and every random draw happens in the same order as
  the JS code. `sim/rng.py` reimplements mulberry32 with explicit 32-bit
  arithmetic, because Python's `random` would give different roads.
  `tests/fixtures/js_parity.json` holds numbers produced by the JS code
  (`python/tools/make_parity_fixture.js`), and the tests check the Python
  side gives exactly the same distances, outcomes and frame counts.
- **Example:**

  ```python
  from sdcar.network import NeuralNetwork
  from sdcar.sim.benchmark import run_benchmark

  results, summary = run_benchmark(NeuralNetwork.random([5, 6, 4]), "highway")
  print(summary.mean, summary.worst)
  ```

- **Real use:** "software in the loop" testing, where the same scenario
  is replayed against new code and the scores compared.
- **Limits:** still the browser's toy physics (no slip, instant speed
  change per frame) and a straight road.

## `training`: evolution without a browser

- **What:** the genetic algorithm (`genetics.py`, a port of
  `src/core/genetics.js`) and a training loop (`trainer.py`) with JSON
  configs and the `sdcar` command.
- **Why:** to train many generations quickly and reproducibly, and to save
  brains the browser can load.
- **How:** elitism, tournament selection, uniform crossover, mutation, and
  a mutation rate that rises while training is stuck. Traffic ignores the
  AI cars, so each car can drive the road alone, which is what lets
  `workers > 1` spread a generation over several processes with exactly
  the same result.
- **Example:**

  ```
  sdcar train --config configs/train_quick.json --out runs/quick
  sdcar bench runs/quick/best_brain.json --seed 1 --roads 10
  ```

- **Real use:** neuroevolution is used for controller and architecture
  search; here it is mostly the baseline the RL phase will be compared to.
- **Limits:** pure Python, so a full 60-car, 30-generation run takes a few
  minutes. The step-activation network cannot be trained with gradients.

## `control`: vehicle model and controllers

- **What:** a kinematic bicycle model, a reference `Path`, and three
  controllers: PID (speed), pure pursuit and Stanley (steering).
- **Why:** the browser car turns by a fixed angle per frame whatever its
  speed. Real cars turn on a radius set by wheelbase and steering angle,
  and need controllers that turn a planned path into steering and throttle.
- **How:** the bicycle model is integrated with RK4 and respects steering
  angle, steering rate and acceleration limits. The PID uses derivative on
  measurement, a derivative filter and anti-windup. Pure pursuit steers
  towards a point a speed-dependent distance ahead; Stanley corrects
  heading and cross-track error at the front axle.
- **Example:**

  ```python
  from sdcar.control.bicycle import KinematicBicycle
  from sdcar.control.path import Path
  from sdcar.control.pure_pursuit import PurePursuit

  path = Path([(0, 0), (20, 0), (40, 10)])
  car, steer = KinematicBicycle(), PurePursuit(path)
  for _ in range(100):
      car.step(0.05, accel=1.0, steer=steer.steer(car.state))
  ```

- **Real use:** pure pursuit and Stanley are still common for path
  tracking at low and medium speed; PID speed control is everywhere.
- **Limits:** no tyre slip, so it is only trustworthy at low lateral
  acceleration. No MPC yet.

## `fusion`: Kalman filters

- **What:** a linear Kalman filter with a constant-velocity model, and an
  EKF that fuses IMU (acceleration, yaw rate) with GPS.
- **Why:** every sensor is noisy and GPS jumps around. Controllers need one
  smooth, honest estimate of where the car is.
- **How:** predict with the motion model, then correct with each
  measurement, weighting by the uncertainties. The EKF linearises the
  motion with its Jacobian. GPS fixes that are statistically impossible
  (NIS beyond the 99.9% chi-square bound) are rejected.
- **Example:**

  ```python
  from sdcar.fusion.ekf import GpsImuEKF

  ekf = GpsImuEKF(gps_std=2.0)
  ekf.predict(dt=0.1, accel=0.5, yaw_rate=0.02)
  nis = ekf.update_gps((1.2, 0.4))  # None if the fix was rejected
  ```

- **Real use:** GPS/IMU fusion is the first layer of localisation on
  practically every autonomous vehicle and drone.
- **Limits:** plain-Python matrices (fine up to about 10 states); no
  unscented filter; noise levels in the tests are made up.

## `planning`: A*, smoothing and a speed profile

- **What:** an occupancy grid, A* with an octile heuristic, line-of-sight
  shortcutting, gradient-descent smoothing and a curvature-limited speed
  profile.
- **Why:** reacting to the next frame is not enough to get round obstacles;
  a car needs a route and a speed for every point on it.
- **How:** obstacles are inflated by the car's radius so the car can be
  planned as a point. A* finds the cheapest grid path; shortcutting drops
  the zig-zags; smoothing rounds the corners without moving into
  obstacles; the speed profile caps speed on bends and makes sure the car
  can accelerate and brake in time.
- **Example:**

  ```python
  from sdcar.planning.astar import astar
  from sdcar.planning.grid import OccupancyGrid

  grid = OccupancyGrid.from_strings(["....", ".##.", "...."])
  print(astar(grid, (0, 0), (2, 3)).cells)
  ```

- **Real use:** grid search is how many parking and warehouse robots plan;
  road cars mostly use lattice or sampling planners built on the same
  ideas.
- **Limits:** the smoothed path has no hard curvature limit. Hybrid A* or
  a lattice planner would plan in the car's own motion instead.

## `examples/plan_and_track.py`: all of it together

Plans round two walls, then drives the plan with pure pursuit and PID,
steering from the EKF's estimate rather than the true position. `--sweep
100` runs 100 noise seeds and counts the bad outcomes. At the time of
writing, with 2 m GPS noise: 3 of 100 runs touched a wall briefly and 1
stopped just over 3 m from the goal. That is the number to beat.
