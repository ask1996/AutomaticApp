"""Command line for the perception demos: ``python -m sdcar.perception``."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .detector import VehicleDetector, train_detector
from .pipeline import default_camera, demo_scene, simulate_drive
from .scene import Renderer


def write_ppm(path: Path, image: np.ndarray) -> None:
    """Save an RGB image; PPM needs no library and most viewers open it."""
    data = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    header = f"P6\n{data.shape[1]} {data.shape[0]}\n255\n".encode()
    path.write_bytes(header + data.tobytes())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m sdcar.perception")
    parser.add_argument("--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    drive = commands.add_parser("drive", help="run perception on a simulated drive")
    drive.add_argument("--weather", default="clear")
    drive.add_argument("--frames", type=int, default=40)
    drive.add_argument("--seed", type=int, default=0)
    drive.add_argument("--detector", type=Path, help="a file written by 'train'")
    train = commands.add_parser("train", help="train the camera vehicle detector")
    train.add_argument("--scenes", type=int, default=40)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--out", type=Path, required=True)
    render = commands.add_parser("render", help="save the demo scene as an image")
    render.add_argument("--weather", default="clear")
    render.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    if args.command == "drive":
        detector = VehicleDetector.load(args.detector) if args.detector else None
        report = simulate_drive(
            demo_scene(args.weather), args.frames, detector=detector, seed=args.seed
        )
        print("\n".join(report.lines()))
    elif args.command == "train":
        detector = train_detector(default_camera(), args.scenes, args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        detector.save(args.out)
        print(f"saved {args.out}")
    else:
        frame = Renderer(default_camera()).render(demo_scene(args.weather))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_ppm(args.out, frame.image)
        print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
