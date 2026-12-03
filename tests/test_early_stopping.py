"""Early stopping w pętli treningowej (train.train.run) - mały model na CPU, kilka sekund."""
import json
import tempfile
from pathlib import Path

import pytest
import torch

from train.train import load_config, run
from train.checkpoints import load_checkpoint

BASE = ["device=cpu", "train.steps=200", "train.eval_every=10", "train.log_every=10",
        "train.batch_size=8", "train.eval_episodes=8", "train.num_threads=1"]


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
        assert set(res["at_best"]) == {"val"}  # Testy są domyślnie odroczone.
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


@pytest.mark.parametrize("stop_after", [15, 20, 30])
def test_resume_preserves_stop_and_weights(tmp_path, stop_after):
    cfg = load_config("experiments/configs/gru.yaml", BASE + [f"out_dir={tmp_path}",
        "train.early_stopping={patience: 2, min_delta: 10, monitor: val_loss}"])
    cfg["name"] = "full"
    full = run(cfg)
    cfg["name"] = "resumed"
    run(cfg, stop_after=stop_after)
    resumed = run(cfg, resume=True)
    for key in ("steps", "best_step", "early_stopped", "best", "final"):
        assert resumed[key] == full[key]
    a = load_checkpoint(tmp_path / "full/seed0/last.pt")
    b = load_checkpoint(tmp_path / "resumed/seed0/last.pt")
    assert a["early_stopping"] == b["early_stopping"]
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])


def test_tests_only_after_training(tmp_path):
    res, d = _run(["train.evaluate_tests=true",
                  "train.early_stopping={patience: 2, min_delta: 10, monitor: val_loss}"], tmp_path)
    assert set(res["at_best"]) == {"val", "test_pairs", "test_x", "test_states"}
    assert "test_pairs" not in (d / "metrics.csv").read_text()


@pytest.mark.parametrize("options", ["patience: 0", "min_delta: -1", "min_delta: .nan"])
def test_invalid_policy(tmp_path, options):
    with pytest.raises(ValueError):
        _run([f"train.early_stopping={{{options}}}"], tmp_path)


def test_unbounded_resume_crosses_5000_and_resets_patience(tmp_path, monkeypatch):
    cfg = load_config("experiments/configs/gru.yaml", BASE + [
        f"out_dir={tmp_path}", "train.steps=null", "train.eval_every=1",
        "train.early_stopping={patience: 2, min_delta: 0.001, monitor: val_loss}",
    ])
    import train.train as trainer
    evaluate = trainer.evaluate
    losses = iter([0.60, 0.60, 0.55, 0.55, 0.55])

    def validation(*args):
        return dict(evaluate(*args), loss=next(losses))

    monkeypatch.setattr(trainer, "evaluate", validation)
    run(cfg, stop_after=1)
    # Przenieś licznik zapisu tuż przed dawną granicę, żeby sprawdzić ją w czterech krokach.
    directory = tmp_path / cfg["name"] / f"seed{cfg['seed']}"
    ck = load_checkpoint(directory / "last.pt")
    ck["step"] = 4999
    torch.save(ck, directory / "last.pt")
    result = run(cfg, resume=True)
    assert result["steps_max"] is None
    assert result["best_step"] == 5001
    assert result["early_stopped"] and result["steps"] == 5003
