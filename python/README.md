# sdcar

The Python side of the self-driving car project. The browser simulator in
the repository root stays the visual demo; this package is where training,
control, estimation and planning code goes.

| Folder | What is in it |
| --- | --- |
| `src/sdcar/` | `geometry`, `network` and `sensor`, ported from the browser |
| `src/sdcar/sim/` | The browser simulator, headless: car, road, traffic, benchmark |
| `src/sdcar/training/` | Genetic algorithm, training loop, config files |
| `src/sdcar/control/` | Bicycle model, PID, pure pursuit, Stanley |
| `src/sdcar/fusion/` | Kalman filter, GPS/IMU extended Kalman filter |
| `src/sdcar/planning/` | Occupancy grid, A*, smoothing, speed profile |
| `configs/` | Training settings as JSON |
| `examples/` | Scripts that put the pieces together |
| `tools/` | Node scripts that produce the reference numbers for the parity tests |
| `tests/` | pytest suite, one folder per package |

Each part is explained in [`docs/python/MODULES.md`](../docs/python/MODULES.md).

## Setup

Python 3.10 or newer. From this folder:

```
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell
source .venv/bin/activate       # Mac / Linux
pip install -e ".[dev]"
```

## Checks

```
pytest
ruff check .
ruff format --check .
```

The `sim` and `training` tests compare against numbers produced by the
JavaScript code (`tests/fixtures/`). If anything in `src/core` changes,
regenerate them from the repository root and commit the result:

```
node python/tools/make_parity_fixture.js
node python/tools/make_genetics_fixture.js
```

## Training from the command line

```
sdcar train --config configs/train_quick.json --out runs/quick
sdcar bench runs/quick/best_brain.json --seed 1 --roads 10
```

`train` writes `best_brain.json` (the browser's **Import** button loads
it), `history.csv`, `config.json` and `benchmark.json` into the output
folder. `runs/` is ignored by git. Add `--workers 4` to use four processes;
the result is the same as with one.

## The end-to-end demo

```
python examples/plan_and_track.py
python examples/plan_and_track.py --sweep 100
```

Plans a route round two walls, then drives it with steering and speed
control fed by a Kalman filter instead of the true position. Simulation
only, with made-up noise levels.
