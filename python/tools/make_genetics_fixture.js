// Writes python/tests/fixtures/js_genetics.json: one seeded breeding step
// from the JavaScript genetic algorithm, for the Python port to match.
//
//     node python/tools/make_genetics_fixture.js
const fs = require("fs");
const path = require("path");
const { load, lookup } = require("../../tests/load");

const ctx = load("src/core/random.js", "src/core/math.js", "src/core/network.js",
    "src/core/genetics.js");
const NeuralNetwork = lookup(ctx, "NeuralNetwork");
const Genetics = lookup(ctx, "Genetics");
const plain = value => JSON.parse(JSON.stringify(value));

const make = ctx.createRng("population");
const entries = Array.from({ length: 8 }, (_, i) => ({
    brain: plain(new NeuralNetwork([5, 6, 4], make)),
    // Some ties on purpose, to check the rank order is stable.
    fitness: [120, 40, 300, 40, 0, 300, 75, 10][i],
}));

const children = Genetics.nextGeneration(entries, {
    count: 10, eliteCount: 2, mutationRate: 0.2, tournamentSize: 3,
    rng: ctx.createRng("breed"),
}).map(plain);

const diversity = Genetics.diversity(entries.map(e => e.brain), {
    samples: 50, rng: ctx.createRng("diversity"),
});

const out = path.join(__dirname, "..", "tests", "fixtures", "js_genetics.json");
fs.writeFileSync(out, JSON.stringify({ entries, children, diversity }) + "\n");
console.log("wrote " + path.relative(process.cwd(), out));
