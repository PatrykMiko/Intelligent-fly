"""Early stopping w pętli treningowej (train.train.run) - mały model na CPU, kilka sekund."""
import json
import tempfile
from pathlib import Path

import pytest

from train.train import load_config, run

BASE = ["device=cpu", "train.steps=200", "train.eval_every=10", "train.log_every=10",
        "train.batch_size=8", "train.eval_episodes=8"]


def _run(extra, tmp):
    cfg = load_config("experiments/configs/gru.yaml", BASE + [f"out_dir={tmp}"] + extra)
    return run(cfg), Path(tmp) / cfg["name"] / f"seed{cfg['seed']}"


def test_stops_when_no_improvement():
    # min_delta=10 => po pierwszej ewaluacji nic nie może się "poprawić" o 10 => stop po patience=2 kolejnych
    with tempfile.TemporaryDirectory() as tmp:
        res, d = _run(["train.early_stopping={patience: 2, min_delta: 10, monitor: val_loss}"], tmp)
        assert res["early_stopped"] is True
        assert res["steps"] == 30 and res["steps_max"] == 200       # ewaluacje w 10, 20, 30; stop w 30
        assert res["best_step"] == 10
        assert set(res["at_best"]) == {"val", "test_pairs", "test_x", "test_states"}
        assert (d / "best.pt").exists() and (d / "last.pt").exists()
        assert json.loads((d / "results.json").read_text(encoding="utf-8"))["best_step"] == 10


def test_disabled_runs_all_steps():
    with tempfile.TemporaryDirectory() as tmp:
        res, _ = _run([], tmp)
        assert res["early_stopped"] is False
        assert res["steps"] == 200 and res["monitor"] == "val_exact"


def test_rejects_unknown_monitor():
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError):
            _run(["train.early_stopping={monitor: nonsense}"], tmp)
