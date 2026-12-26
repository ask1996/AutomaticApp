"""Command line entry point: ``sdcar train`` and ``sdcar bench``.

Installed as the ``sdcar`` command by ``pip install -e .``; also runs as
``python -m sdcar``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from .network import NeuralNetwork
from .sim.benchmark import run_benchmark
from .training.config import TrainConfig
from .training.trainer import Trainer


def _load_brain(path: str) -> NeuralNetwork:
    return NeuralNetwork.from_dict(json.loads(Path(path).read_text("utf-8")))


def cmd_train(args: argparse.Namespace) -> int:
    config = TrainConfig.load(args.config) if args.config else TrainConfig()
    overrides = {
        k: v
        for k, v in {
            "generations": args.generations,
            "population": args.population,
            "workers": args.workers,
        }.items()
        if v is not None
    }
    if overrides:
        config = TrainConfig.from_dict({**config.to_dict(), **overrides})
    start = _load_brain(args.brain) if args.brain else None
    trainer = Trainer(config, start_brain=start)
    trainer.run()
    out = trainer.save(args.out)
    summary = trainer.benchmark()
    (out / "benchmark.json").write_text(
        json.dumps(summary.to_dict(), indent=2) + "\n", "utf-8"
    )
    print(f"best training distance: {trainer.best_fitness:.0f}px")
    print(
        f"benchmark on {summary.roads} unseen roads: mean {summary.mean}px, "
        f"worst {summary.worst}px, best {summary.best}px"
    )
    print(f"saved to {out}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    brain = _load_brain(args.brain)
    results, summary = run_benchmark(
        brain, args.seed, roads=args.roads, ramp_distance=args.ramp
    )
    for r in results:
        print(f"{r.seed:<24} {r.distance:>6}px  {r.outcome:<8} {r.frames} frames")
    print(
        f"mean {summary.mean}px  worst {summary.worst}px  best {summary.best}px  "
        f"timeouts {summary.outcomes['timeout']}/{summary.roads}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sdcar", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="evolve brains headlessly")
    train.add_argument("--config", help="JSON config file (see python/configs)")
    train.add_argument("--out", default="runs/latest", help="output folder")
    train.add_argument("--brain", help="start from this brain JSON")
    train.add_argument("--generations", type=int)
    train.add_argument("--population", type=int)
    train.add_argument("--workers", type=int)
    train.set_defaults(func=cmd_train)

    bench = sub.add_parser("bench", help="score a brain on unseen roads")
    bench.add_argument("brain", help="brain JSON saved by the browser or sdcar train")
    bench.add_argument("--seed", default="1", help="course seed (as in the browser)")
    bench.add_argument("--roads", type=int, default=10)
    bench.add_argument("--ramp", type=float, default=0, help="ramp distance, 0 = off")
    bench.set_defaults(func=cmd_bench)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.func(args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
