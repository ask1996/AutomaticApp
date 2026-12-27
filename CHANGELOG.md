# Changelog

Notable changes to the simulator. Dates are when the change reached `main`.

## 2026-12-20

### Added

- `sdcar.sim`: the browser simulator in Python (seeded random numbers,
  car physics, endless traffic, benchmark). It gives exactly the same
  distances as the browser for the same brain and seed, checked against
  numbers produced by the JS code.
- `sdcar.training` and the `sdcar` command: the genetic algorithm and a
  headless training loop with JSON configs (`python/configs/`). Brains it
  saves load in the browser.
- `sdcar.control`: kinematic bicycle model, PID speed control, pure
  pursuit and Stanley steering.
- `sdcar.fusion`: Kalman filter and a GPS/IMU extended Kalman filter that
  rejects GPS jumps.
- `sdcar.planning`: A* on an occupancy grid, path smoothing and a speed
  profile.
- `python/examples/plan_and_track.py`, which runs planning, estimation and
  control together, and `docs/python/MODULES.md` describing each part.

## 2026-12-19

### Added

- A Python package, `sdcar`, under `python/`. It has ports of the
  geometry helpers, the ray sensor and the neural network, with tests and
  its own CI job. The browser simulator is unchanged.
- `docs/ROADMAP.md` with the plan for the next phases of the project.
- `docs/DEPLOYMENTS.md`, a log of which branch reached `main` on which day.

### Fixed

- `package.json` pointed at a repository called AutomaticCarApp.

## 2026-12-17

### Added

- **Benchmark** (`B`) drives the saved brain on 10 endless roads it never
  trained on and shows the mean, worst and best distance, to tell a brain
  that can drive from one that memorised its road.
- The HUD says how a generation ended: all crashed, all stalled, time's
  up, or a mix.

### Changed

- **Save** asks before replacing a saved brain that went further than the
  leader, and records the furthest distance the leader reached.

### Fixed

- A manual restart no longer keeps showing the boosted mutation rate of
  the last auto-evolved generation on the HUD.
- The control panel scrolls when it is taller than the window. Before,
  Restart, Help and the replay controls were cut off and could not be
  reached on most screens.

## 2026-12-16

### Added

- Settings are remembered across reloads, and **Share Settings** copies a
  link that opens the simulator with the same settings.
- **Export Session** / **Import Session** move the saved brain, hall of
  fame, generation history, presets and settings to another browser.
- Hall of fame panel with a **Use** button per brain and a one-line
  training summary.
- Keyboard help (`?` or `H`) and a frames / steps per second meter (`F`).

### Changed

- Scripts moved into `src/core`, `src/ui` and `src/app`, and styles into
  `css/`. `main.js` was split into one file per feature.
- Every export uses one shared download helper.

### Fixed

- With auto-evolve on, the simulation no longer freezes when a generation
  ends on the last step of a frame (the new leader was drawn before its
  sensor had cast any rays).
