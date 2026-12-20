# SelfDrivingCar
Self Driving Car | Neural Network project

A browser simulation where a population of cars learns to drive through
traffic. Each car has a small neural network for a brain; the best driver of
each generation is saved and mutated to seed the next one.

## Running it

No build step or dependencies. Open `index.html` in a browser.

1. Let the cars run. The one that gets furthest is highlighted.
2. Click **Save** to store the leader's brain in `localStorage`.
3. Click **Restart** (or reload the page). New cars start from the saved brain
   with small random mutations.
4. Repeat until a car gets through the traffic. **Delete** clears the saved
   brain and starts from scratch.

### Keyboard shortcuts

| Key | Action | 
| --- | --- |
| `S` | Save the leader's brain |
| `R` | Restart the generation |
| `B` | Benchmark the saved brain on unseen roads |
| `P` | Pause or resume training |
| `+` / `-` | Speed the simulation up / down (1× to 16×) |
| `Space` | Pause or resume a replay |
| `←` / `→` | Step one frame back / forward in a paused replay |
| `F` | Show or hide the frames / steps per second meter |
| `?` / `H` | Show or hide the list of shortcuts (`Esc` closes it) |

## Training tips

- **Start wide, then narrow.** Early on, use **Explore** (many cars, high
  mutation) to find any brain that gets past the first traffic. Once one
  does, Save it and switch to **Exploit** (few cars, low mutation) to
  polish it without losing what it learned.
- **Save only real progress.** Save when the leader beats the previous
  best (the HUD distance and the chart's Best value). Saving a worse run
  throws away the better brain.
- **Use checkpoints before experiments.** **+ Checkpoint** stores the
  sliders and the current leader's brain, so you can try a risky mutation
  rate and go back if it makes things worse.
- **Stuck at the same spot?** Raise the mutation rate for a few
  generations; the population is probably too similar to escape.
- **Pause to inspect.** Press `P` to freeze the cars and look at the
  sensor rays and the network diagram at the moment of a crash.
- **Benchmark before you trust it.** A brain that does well on its
  training road may have only memorised it. Press `B` to drive it on ten
  roads it has never seen; a high worst score is the sign it can drive.

## How it works

- **Sensors** (`src/core/sensor.js`): each car casts 5 rays across a 90 degree arc in
  front of it. A reading is how close the nearest road border or traffic car
  is along that ray (0 = nothing, 1 = touching).
- **Brain** (`src/core/network.js`): a feed-forward network with layers `[5, 6, 4]`.
  The 5 inputs are the sensor readings; the 4 outputs are forward, left,
  right and reverse. A neuron fires (1) when its weighted input sum is above
  its bias, otherwise it outputs 0.
- **Evolution** (`src/app/evolution.js`, `src/core/genetics.js`): by default every generation
  spawns N cars from the saved brain, mutated by
  `NeuralNetwork.mutate(brain, rate)`. With **Auto-evolve** on, the end of a
  generation instead ranks every car by the furthest distance it reached,
  saves the best brain if it is a new record, and breeds the next
  generation: the top 5% are copied unchanged (elitism), and every other
  car is a child of two parents chosen by tournament selection, combined by
  uniform crossover and then mutated. With **Adaptive mut.** ticked, the mutation
  rate rises while the best distance has not improved for three
  generations. Each generation's stats also record the population's
  diversity, and **Export Stats** downloads the history as CSV.
  Auto-evolve also keeps a **hall of fame** of the five best brains ever
  seen (shown as `HoF n` under the best distance) and puts one of them back
  into every new generation, so good solutions from long ago keep
  competing. The **Population** and **Mutation**
  sliders, and the Explore / Balanced / Exploit presets, tune both modes.
- **Generation lifecycle**: a generation ends when every car is out. A car
  is out when it crashes, when it makes no forward progress for 300 steps
  (stalled), or when the generation reaches its 3600-step (one minute)
  time limit. Out cars stop moving, sensing and thinking. Each generation
  records the best, mean and median distance and how many cars crashed,
  stalled or timed out.
- **Courses** (`src/core/traffic.js`): **Classic** is a fixed layout of 13 traffic
  cars. **Endless** generates rows of traffic ahead of the leader from the
  seed box: each row blocks 1 or 2 of the 3 lanes, so it can always be
  passed, and rows behind every car are removed. The same seed gives the
  same road for every generation; a new seed tests whether a brain
  generalises or only memorised its course. With **Ramp** ticked the endless
  course starts easy and, over its first 8000px, rows block more lanes and
  come closer together. **New road each gen** gives generation N the road
  for seed `<seed>#N`, so brains are trained on many roads instead of
  memorising one.
- **Speed**: the Speed selector (or `+` / `-`) runs up to 16 simulation
  steps per drawn frame. Everything except drawing runs per step, so
  results match 1×.
- **Reproducibility** (`src/core/random.js`): networks, mutation, the genetic
  operators and the endless course all take an injectable `rng`;
  `createRng(seed)` makes any of them repeatable.
- **Physics and collisions** (`src/core/car.js`, `src/core/intersection.js`): cars accelerate, brake,
  and steer with friction. A car is damaged when its polygon intersects a
  road border or another car. Each car keeps an axis-aligned bounding box,
  and collision and sensor checks skip anything whose box is out of reach
  before doing the exact segment tests.

## Project layout

For how a simulation step and a generation flow through these files, see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| File | Purpose |
| --- | --- |
| `index.html` | Page layout and controls |
| `css/base.css` | Page layout, canvases, shared button styles |
| `css/controls.css` | Training sliders, speed, course and evolve options |
| `css/presets.css` | Preset buttons and the custom preset list |
| `css/replay.css` | Replay controls |
| `css/overlays.css` | Drop overlay and status toast |
| `css/panels.css` | Session buttons, hall of fame panel, help dialog |
| `src/main.js` | Entry point: restores settings, creates the starting state, runs the animation loop |
| `src/core/random.js` | Seeded random numbers: `createRng`, `randomInt`, `shuffled` |
| `src/core/math.js` | `lerp` |
| `src/core/bounds.js` | Bounding boxes for the collision broad phase |
| `src/core/intersection.js` | Segment and polygon intersection |
| `src/core/color.js` | Colours for weights and activations |
| `src/core/network.js` | Neural network and mutation |
| `src/core/sensor.js` | Ray casting |
| `src/core/road.js` | Lanes and road borders |
| `src/core/controls.js` | Keyboard and dummy-traffic controls |
| `src/core/car.js` | Car physics, collision and drawing |
| `src/core/genetics.js` | Fitness, ranking, tournament selection, crossover, next generation |
| `src/core/hallOfFame.js` | The best brains kept across generations |
| `src/core/traffic.js` | Endless procedural traffic generator |
| `src/core/stats.js` | Per-generation stats, summaries and CSV |
| `src/core/benchmark.js` | Drives one brain on unseen endless roads and scores it |
| `src/core/trainingSummary.js` | Best distance, recent gain and stagnation in one line |
| `src/core/perfMeter.js` | Frames and simulation steps per second |
| `src/ui/visualizer.js` | Draws the live network on the right-hand canvas |
| `src/ui/statsChart.js` | Distance-per-generation chart |
| `src/ui/perfOverlay.js` | Performance readout (F) |
| `src/app/config.js` | Simulation constants (start line, car size, limits) |
| `src/app/canvas.js` | Canvases, drawing contexts and the road |
| `src/app/storage.js` | Safe JSON reads from `localStorage` |
| `src/app/download.js` | Saves text as a downloaded file |
| `src/app/settingsSchema.js` | Every training setting, its range and its share-link name |
| `src/app/settingsStore.js` | Remembers settings across reloads |
| `src/app/urlSettings.js` | Share links with settings in the URL |
| `src/app/settings.js` | Reads sliders, selects and checkboxes |
| `src/app/toast.js` | Status messages |
| `src/app/brainValidation.js` | Checks a loaded brain fits the network |
| `src/app/geometry.js` | Car outlines and point-in-polygon |
| `src/app/course.js` | Classic and endless course traffic |
| `src/app/bestBrain.js` | Saving, loading and deleting the best brain |
| `src/app/evolution.js` | Auto-evolve and the hall of fame |
| `src/app/simulation.js` | Creating cars, restarting and one simulation tick |
| `src/app/benchmarkRunner.js` | The Benchmark button: runs roads between frames, shows the result |
| `src/app/presets.js` | Built-in and custom presets, checkpoints |
| `src/app/checkpointFile.js` | Checkpoint file export and validated import |
| `src/app/presetBundle.js` | Export and import of every preset in one file |
| `src/app/presetList.js` | The custom preset list in the side panel |
| `src/app/replayRecorder.js` | Recording runs and validating replay data |
| `src/app/replayPlayer.js` | Replay playback, scrubbing and drawing |
| `src/app/replayInput.js` | Clicking and hovering cars in a paused replay |
| `src/app/replayFile.js` | Replay export and import |
| `src/app/brainFile.js` | Brain export and import |
| `src/app/statsActions.js` | Export Stats and Clear Stats |
| `src/app/sessionFile.js` | Training session export and validated import |
| `src/app/hallOfFamePanel.js` | Hall of fame list with Use buttons |
| `src/app/helpOverlay.js` | Keyboard shortcut list and help dialog |
| `src/app/importRouter.js` | Works out which kind of file is being imported |
| `src/app/dropImport.js` | Drag-and-drop import of any app file |
| `src/app/hud.js` | Heads-up display over the simulation |
| `src/app/keyboard.js` | Keyboard shortcuts |

## Tests

Unit tests use Node's built-in test runner (Node 18 or newer), no install
needed:

```
npm test
npm run check   # syntax-check every script that index.html loads
```

GitHub Actions runs the same tests on Node 18, 20 and 22 for every push to
`main` and every pull request (`.github/workflows/test.yml`). Python checks
are described in the Python package section below.

## Python package

`python/` holds the Python side of the project, a package called `sdcar`.
It starts with ports of the geometry helpers, the ray sensor and the neural
network, written to give the same numbers as the JavaScript code so a brain
saved in the browser can be loaded and checked in Python. It does not drive
a car on its own yet. See [`python/README.md`](python/README.md) for setup
and [`docs/ROADMAP.md`](docs/ROADMAP.md) for where it is going.

## Checkpoint files

Every custom preset row has a ⤓ button that downloads it as `checkpoint-<name>.json`: the population and mutation sliders, plus the brain, generation and distance if the preset is a checkpoint. **Import File** under Presets adds such a file to the list on another browser or machine. Importing never applies the checkpoint and never overwrites an existing one; a name that is already taken gets a ` (2)` suffix.

Files are validated before anything is stored: slider values must be inside the slider ranges and the brain must match the network's layer sizes with finite weights. The plain **Import** button (bare brain file) runs the same brain check.

You can also drag any of the JSON files onto the page instead of picking the right button. The file is routed by what is inside it, not its name: a typed checkpoint envelope goes to the preset list, an array of frames becomes the current replay, and an object with `levels` is treated as a brain. Several files can be dropped at once; presets and the replay are added first, and a brain asks for confirmation last because applying it reloads the page. Anything that fails validation is listed by filename in one message.

## Preset bundles

**Export All** under Presets downloads every custom preset and checkpoint as one `presets-YYYY-MM-DD.json` file. Import it with **Import File** or by dropping it on the page; both paths unpack it the same way.

A bundle is its own file type (`self-driving-car/preset-bundle`, version 1) whose `presets` array holds ordinary version 1 checkpoint objects, so every entry goes through exactly the same validation as a single checkpoint file. Entries are checked one by one: a broken entry (out-of-range slider, a brain from a different network) is reported by its position and name and skipped, and the valid ones are still added. All valid entries are written in one step, nothing is overwritten (taken names get a ` (2)` suffix, including duplicates inside the bundle), and nothing is applied, so the saved brain and the current run are left alone.

## Remembered settings and share links

Every training control (population, mutation, speed, course, seed, ramp,
new road each generation, auto-evolve, adaptive mutation and ghosts) is
saved in `localStorage` when it changes and restored on the next visit.

**Share Settings** copies a link such as
`index.html?pop=80&mut=0.15&course=endless&seed=highway&auto=1`. Opening it
applies those settings on top of the remembered ones. Values are checked
against the slider ranges and allowed choices, so a bad or hand-edited link
is ignored rather than breaking the page.

| Query | Setting |
| --- | --- |
| `pop` | Population (20 to 200, steps of 10) |
| `mut` | Mutation rate (0 to 1) |
| `speed` | Simulation speed (1, 2, 4, 8 or 16) |
| `course` | `classic` or `endless` |
| `seed` | Endless course seed |
| `ramp`, `rotate`, `auto`, `adapt` | Checkboxes, `1` or `0` |
| `ghosts` | Cars recorded for replay (0 to 20) |

## Training sessions

**Export Session** downloads `session-YYYY-MM-DD.json` with everything
this browser has learned: the saved brain and its distance, the hall of
fame, the generation history, custom presets and checkpoints, and the
training settings. **Import Session** (or dropping the file on the page,
on its own) asks for confirmation, replaces all of it and reloads.

Each part is validated separately. A brain from a different network, a
broken hall of fame entry or an out-of-range preset is listed and skipped;
the rest is still restored.

## Benchmark

**Benchmark** (or `B`) drives the saved brain, unmutated and on its own,
on 10 endless roads it was never trained on, and lists the mean, worst and
best distance and how many roads it was still driving at the time limit.
With no saved brain it benchmarks the current leader. The roads use the
seeds `<seed>/bench-1` to `<seed>/bench-10`, where `<seed>` is the Course
seed box, and follow the Ramp checkbox, so they are the same kind of road
as the training ones but never one of them. The same brain and seed always
give the same score, so you can compare brains fairly.

The roads run a slice at a time between frames, so training carries on
while the benchmark runs. Each road's result is also printed as a table
in the browser console.

## Hall of fame panel

The **Hall of fame** panel lists the brains auto-evolve has kept, best
first. **Use** makes that brain the saved brain and restarts from it. The
line above the list summarises training: the best distance and its
generation, the change over the last 10 generations and how many
generations the best has stood.
