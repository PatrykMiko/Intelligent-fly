import pytest

from experiments import connectome_long as long
from scripts.prepare_connectome import lock
from train.train import load_config, run


def test_resume_through_launcher_and_cached_completion(tmp_path, monkeypatch):
    cfg = load_config(long.CONFIG)
    cfg.update(out_dir=str(tmp_path), device="cpu")
    cfg["model"]["graph"] = dict(kind="random_layered", n_input=4, n_sensor=3, n_hidden=8,
                                 n_hidden_layers=1, motor_per_leg=1, p_ff=0.8)
    assert cfg["train"]["steps"] is None
    cfg["train"].update(eval_every=1, eval_episodes=1, batch_size=1, num_threads=1)
    cfg["train"]["early_stopping"].update(patience=2, min_delta=10)
    calls = []

    def interrupted(cfg, resume):
        calls.append(resume)
        if not resume:
            run(cfg, stop_after=2)
            raise KeyboardInterrupt
        result = run(cfg, resume=True)
        assert result["steps_max"] is None
        assert result["steps"] == 3 and result["early_stopped"] and result["best_step"] == 1
        return result

    monkeypatch.setattr(long, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        long.train_or_resume(cfg)
    long.train_or_resume(cfg)
    long.train_or_resume(cfg)
    assert calls == [False, True]
    with lock(tmp_path / ".worker.lock"), pytest.raises(RuntimeError):
        long.train_or_resume(cfg)
