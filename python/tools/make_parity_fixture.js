// Writes python/tests/fixtures/js_parity.json: numbers produced by the
// JavaScript simulator that the Python port must reproduce exactly.
//
// Run from the repository root after changing anything under src/core:
//
//     node python/tools/make_parity_fixture.js
//
// JavaScript is used here only because the reference numbers have to come
// from the real browser code.
const fs = require("fs");
const path = require("path");
const { load, lookup } = require("../../tests/load");

const ctx = load(
    "src/core/random.js", "src/core/math.js", "src/core/bounds.js",
    "src/core/intersection.js", "src/core/network.js", "src/core/sensor.js",
    "src/core/controls.js", "src/core/car.js", "src/core/road.js",
    "src/core/traffic.js", "src/core/genetics.js", "src/core/benchmark.js"
);
const NeuralNetwork = lookup(ctx, "NeuralNetwork");
const Road = lookup(ctx, "Road");
const TrafficGenerator = lookup(ctx, "TrafficGenerator");
const Benchmark = lookup(ctx, "Benchmark");
const plain = value => JSON.parse(JSON.stringify(value));

const rngSeeds = ["1", "highway", "seed with spaces", "ünïcödé", "🚗", ""];
const rng = {};
for (const seed of rngSeeds) {
    const r = ctx.createRng(seed);
    rng[seed] = { hash: ctx.hashSeed(seed), values: Array.from({ length: 8 }, () => r()) };
}

const road = new Road(100, 180, 3);
const traffic = {};
for (const [seed, ramp] of [["highway", 0], ["ramped", 8000]]) {
    const gen = new TrafficGenerator({
        road, rng: ctx.createRng(seed), firstRowY: -100, rampDistance: ramp,
    });
    // Leader standing still far up the road: only spawning happens.
    gen.update(-20000);
    traffic[seed + "/" + ramp] = gen.cars.map(c => ({ lane: c.lane, row: c.row, y: c.y }));
}

// A hand-built brain that always drives forward and nothing else, plus
// some random brains, so the fixture covers both long and short runs.
function forwardOnly() {
    const brain = plain(new NeuralNetwork([5, 6, 4], ctx.createRng("fwd")));
    for (const level of brain.levels) for (const row of level.weights) row.fill(0);
    brain.levels[0].biases.fill(-1);
    brain.levels[1].biases = [-1, 1, 1, 1];
    return brain;
}
const brains = { forward: forwardOnly() };
for (let i = 1; i <= 12; i++) {
    brains["random-" + i] = plain(new NeuralNetwork([5, 6, 4], ctx.createRng("brain-" + i)));
}

const benchmarks = {};
for (const [name, brain] of Object.entries(brains)) {
    for (const ramp of [0, 8000]) {
        const { results } = Benchmark.run(brain, "parity", {
            road, startY: 100, roads: 3, rampDistance: ramp,
        });
        benchmarks[name + "/" + ramp] = results;
    }
}

const out = path.join(__dirname, "..", "tests", "fixtures", "js_parity.json");
fs.writeFileSync(out, JSON.stringify({ rng, traffic, brains, benchmarks }, null, 1) + "\n");
console.log("wrote " + path.relative(process.cwd(), out));
