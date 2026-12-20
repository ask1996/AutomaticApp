# Roadmap

Where this project is heading. The browser simulator stays as the visual
demo; new work goes into the Python package under `python/` unless there is
a concrete reason to use something else.

Each phase lists what it is for, what gets built, and what "done" looks
like. Phases overlap; nothing here is a promise of dates. Results from the
simulator are simulator results and say nothing about how a real car would
behave.

## Phase 1: Tidy up what exists

**Goal:** a Python base that matches the JS simulator exactly, so the two can
be compared and the Python side can run without a browser.

- Port geometry, sensor and network to Python (started, see `python/`).
- Port the car physics, road and traffic, then a headless training loop.
- Load brains saved by the browser and check they drive the same distance.
- Python CI next to the existing Node CI.

**Done when:** a brain trained in the browser scores the same distance on the
same seed in Python.

## Phase 2: Computer vision

**Goal:** perception from camera images instead of ray distances.

- Lane detection on recorded frames (classic OpenCV pipeline first).
- Object detection with a pretrained model (for example a YOLO family model).
- A small evaluation set with labels, so changes are measured, not eyeballed.

**Depends on:** OpenCV, PyTorch. **Deliverable:** notebooks plus a tested
`sdcar.vision` module.

## Phase 3: Navigation and path planning

**Goal:** plan a route and a path instead of reacting frame by frame.

- A* and Dijkstra on a grid or lane graph.
- Smoother local planners (Hybrid A*, lattice or RRT*).
- Curved roads and intersections in the simulator to make planning matter.

**Deliverable:** `sdcar.planning` with tests and a visual demo.

## Phase 4: Deep learning and reinforcement learning

**Goal:** compare the current genetic algorithm against gradient-based
methods on the same task.

- Wrap the headless simulator as a Gymnasium environment.
- Train PPO or SAC (Stable-Baselines3) and compare with neuroevolution on the
  existing 10-seed benchmark.
- Behaviour cloning from recorded human driving.

**Depends on:** Phase 1 headless simulator. **Deliverable:** training scripts,
saved models and a short write-up of the comparison.

## Phase 5: Sensor fusion and vehicle control

**Goal:** more realistic state estimation and control.

- Noisy sensors and a Kalman filter (then EKF) to track position and traffic.
- PID and pure pursuit controllers, then MPC.
- Kinematic bicycle model to replace the current simple car physics.

**Deliverable:** `sdcar.control` and `sdcar.fusion` with tests and plots.

## Phase 6: Simulation and research

**Goal:** move beyond the 2D simulator.

- CARLA experiments (lane keeping, then perception plus control).
- Domain randomisation and testing on unseen scenarios.
- Write-ups of each experiment: setup, numbers, what did not work.

## Phase 7: Bring it together

**Goal:** one pipeline where perception, planning and control talk to each
other, plus the standalone side projects (traffic management, smart
parking and similar) that reuse those pieces.

- Clear interfaces between modules, possibly ROS 2 if it earns its place.
- A single README page that links every demo and result.
