import csv
import json
from pathlib import Path

import pytest

from sdcar.cli import main
from sdcar.network import NeuralNetwork
from sdcar.training.config import TrainConfig
from sdcar.training.trainer import Trainer

CONFIGS = Path(__file__).parents[2] / "configs"
TINY = {"generations": 3, "population": 8, "max_frames": 400, "benchmark_roads": 2}


def test_shipped_configs_load():
    for path in CONFIGS.glob("*.json"):
        TrainConfig.load(path)


@pytest.mark.parametrize(
    "bad",
    [
        {"population": 1},
        {"mutation_rate": 2},
        {"layers": [3, 4]},
        {"workers": 0},
        {"populaton": 10},  # typo must not be ignored
    ],
)
def test_bad_configs_are_rejected(bad):
    with pytest.raises(ValueError):
        TrainConfig.from_dict(bad)


def test_elite_count_rounds_like_the_browser():
    assert TrainConfig(population=60).elite_count == 3
    assert TrainConfig(population=10).elite_count == 1


def test_training_is_reproducible():
    a = Trainer(TrainConfig(**TINY)).run()
    b = Trainer(TrainConfig(**TINY)).run()
    assert [s.best for s in a] == [s.best for s in b]
    assert [s.diversity for s in a] == [s.diversity for s in b]


def test_workers_do_not_change_the_result():
    single = Trainer(TrainConfig(**TINY)).run()
    multi = Trainer(TrainConfig(**TINY, workers=2)).run()
    assert [s.best for s in single] == [s.best for s in multi]


def test_best_brain_never_gets_worse():
    trainer = Trainer(TrainConfig(**{**TINY, "generations": 4}))
    trainer.run()
    assert trainer.best_fitness == max(s.best for s in trainer.history)


def test_start_brain_is_kept_as_first_car():
    brain = NeuralNetwork.random([5, 6, 4])
    trainer = Trainer(TrainConfig(**TINY), start_brain=brain)
    assert trainer.population[0].to_dict() == brain.to_dict()
    assert len(trainer.population) == TINY["population"]


def test_save_writes_browser_loadable_brain(tmp_path):
    trainer = Trainer(TrainConfig(**TINY))
    trainer.run()
    out = trainer.save(tmp_path)
    brain = json.loads((out / "best_brain.json").read_text("utf-8"))
    assert set(brain) == {"levels"}
    NeuralNetwork.from_dict(brain)
    rows = list(csv.DictReader((out / "history.csv").open(encoding="utf-8")))
    assert [int(r["generation"]) for r in rows] == [1, 2, 3]


def test_cli_train_and_bench(tmp_path, capsys):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(TINY), "utf-8")
    out = tmp_path / "run"
    assert main(["train", "--config", str(cfg), "--out", str(out)]) == 0
    assert (out / "benchmark.json").is_file()
    assert main(["bench", str(out / "best_brain.json"), "--roads", "2"]) == 0
    assert "mean" in capsys.readouterr().out


def test_cli_reports_bad_config(tmp_path, capsys):
    cfg = tmp_path / "cfg.json"
    cfg.write_text('{"population": 1}', "utf-8")
    assert main(["train", "--config", str(cfg), "--out", str(tmp_path)]) == 2
    assert "population" in capsys.readouterr().err
