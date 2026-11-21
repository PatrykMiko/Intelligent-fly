"""Regresje decyzji o stabilności, izolacji testów i wznawiania nowej serii."""
import copy
import csv
import json
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
from experiments import random_baseline as suite
from train.train import run, source_fingerprint


def base(root, *, tiny=False):
    cfg = suite.load_config(suite.ROOT / "experiments/configs/rate_stable.yaml")
    cfg.update(device="cpu", out_dir=str(root))
    cfg["task"]["screen_encoding"] = "binary"
    cfg["train"].update(steps=20000, lr_schedule="constant", num_threads=1)
    if tiny:
        cfg["task"]["seq_len"] = 2
        cfg["model"]["inner_steps"] = 4
        cfg["model"]["graph"].update(n_input=4, n_sensor=3, n_hidden=8, n_hidden_layers=1,
                                       motor_per_leg=1, p_ff=0.8, p_rec=0.1, p_fb=0.1)
        cfg["train"].update(steps=4, batch_size=2, eval_every=2, log_every=1, eval_episodes=2,
                             eval_chunk=8, microbatch_size=4, diagnostic_batch_size=1)
    return cfg


def fake_group(root, cfg, values):
    cfg["train"]["eval_every"] = 1000
    for seed in suite.SEEDS:
        directory = root / cfg["name"] / f"seed{seed}"
        directory.mkdir(parents=True)
        v = values[seed]
        steps = list(range(1000, 20001, 1000))
        (directory / "config.yaml").write_text(yaml.safe_dump(suite.configuration(cfg, cfg["name"], seed)))
        suite.save_json(directory / "results.json", {
            "status": "complete", "steps": 20000, "seed": seed, "source_sha256": source_fingerprint(),
            "best": {"val": {"exact": max(v)}}, "final": {"val": {"exact": v[-1]}},
            "best_step": steps[v.index(max(v))], "seconds": 1, "graph_sha256": "graph",
        })
        with (directory / "metrics.csv").open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["step", "split", "exact"])
            w.writerows((s, "val", x) for s, x in zip(steps, v))
        with (directory / "telemetry.csv").open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["step", "grad_norm"])
            w.writerows((s, 0.1) for s in steps)
        suite.save_json(directory / "graph_report.json", {"all_legs_receive_both_inputs": True, "sha256": "graph"})


def test_high_best_checkpoint_cannot_hide_late_collapse(tmp_path):
    cfg = suite.candidate(base(tmp_path), suite.BASELINE)
    values = [[0.9] * 20 for _ in suite.SEEDS]
    values[3][17] = 0.1
    fake_group(tmp_path, cfg, values)
    result = suite.assess(tmp_path, cfg)
    assert result["checks"]["validation_quality"]
    assert not result["checks"]["tail_stable"] and not result["passed"]
    assert suite.slow_needed(result)
    assert result["diagnostics"][3]["tail_drawdown"] == pytest.approx(0.8)


def test_early_collapse_is_reported_but_stable_tail_passes(tmp_path):
    cfg = suite.candidate(base(tmp_path), suite.BASELINE)
    values = [[0.9] * 20 for _ in suite.SEEDS]
    values[0][5] = 0.1
    fake_group(tmp_path, cfg, values)
    result = suite.assess(tmp_path, cfg)
    assert result["passed"] and not suite.slow_needed(result)
    assert result["diagnostics"][0]["full_drawdown"] == pytest.approx(0.8)


def test_slow_variant_selected_on_validation_not_test_and_selection_frozen(tmp_path):
    cfg = base(tmp_path); cfg["train"]["eval_every"] = 1000
    values = [[0.95] * 20 for _ in suite.SEEDS]
    values[0][-1] = 0.5
    fake_group(tmp_path, suite.candidate(cfg, suite.BASELINE), values)
    fake_group(tmp_path, suite.candidate(cfg, suite.SLOW), [[0.8] * 20 for _ in suite.SEEDS])
    suite.save_json(tmp_path / suite.BASELINE / "seed0/best_evaluation.json", {"test_pairs": 1.0})
    selection = suite.select(tmp_path, cfg)
    assert selection["selected"] == suite.SLOW
    assert suite.select(tmp_path, cfg) == selection
    with pytest.raises(ValueError, match="Zamknięty"):
        suite.save_json(tmp_path / "selection.json", {"selected": suite.BASELINE}, frozen=True)


def test_weak_seed_not_removed_and_stable_underfit_does_not_trigger_slow(tmp_path):
    cfg = base(tmp_path); cfg["train"]["eval_every"] = 1000
    fake_group(tmp_path, suite.candidate(cfg, suite.BASELINE), [[0.9] * 20] * 4 + [[0.1] * 20])
    result = suite.select(tmp_path, cfg)
    assert result["selected"] is None and not result["slow_dynamics_required"]
    assert result["variants"][suite.BASELINE]["validation"]["min"] == 0.1
    assert suite.write_report(tmp_path, result)["status"] == "needs_review"


def test_shortened_real_suite_resumes_without_retraining_and_stops_before_tests(tmp_path):
    cfg = base(tmp_path, tiny=True)
    first_cfg = suite.configuration(cfg, suite.BASELINE, 0)
    assert run(first_cfg, stop_after=2)["status"] == "interrupted"
    result = suite.execute(tmp_path, cfg, 2)
    assert result["status"] == "needs_review"
    assert not result["summaries"][suite.BASELINE]["checks"]["full_budget"]
    checkpoints = list(tmp_path.glob("*/seed*/best.pt"))
    before = {p: p.stat().st_mtime_ns for p in checkpoints}
    assert not list(tmp_path.glob("*/seed*/best_evaluation.json"))
    assert suite.execute(tmp_path, cfg, 2) == result
    assert before == {p: p.stat().st_mtime_ns for p in checkpoints}


def test_full_branch_with_real_tiny_training_and_evaluation_cache(tmp_path, monkeypatch):
    # Celowo łagodne progi WYŁĄCZNIE w teście przepływu sterowania.
    monkeypatch.setattr(suite, "POLICY", suite.POLICY | {"minimum_steps": 4, "mean_min": 0,
                        "worst_min": 0, "sd_max": 1, "tail_drawdown_max": 1, "best_last_gap_max": 1})
    cfg = base(tmp_path, tiny=True)
    result = suite.execute(tmp_path, cfg, 2)
    assert result["status"] == "random_baseline_ready"
    assert len(result["evaluations"]) == 4
    assert len(list(tmp_path.glob("*/seed*/best.pt"))) == 20
    e = tmp_path / suite.BASELINE / "seed0/best_evaluation.json"
    before = e.stat().st_mtime_ns
    assert suite.execute(tmp_path, cfg, 2) == result
    assert e.stat().st_mtime_ns == before
    report = json.loads(e.read_text()); report["eval_episodes"] += 1
    e.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Nieaktualna"):
        suite.evaluate_group(tmp_path, suite.candidate(cfg, suite.BASELINE), 2)
    # Nawet przy zaliczonej walidacji słabe testy blokują gotowość; nie zmieniają wyboru.
    poor = copy.deepcopy(result["evaluations"])
    poor[suite.BASELINE]["tests"]["test_x"] = suite.describe([0.0] * 5)
    monkeypatch.setitem(suite.POLICY, "mean_min", 0.75)
    selection = suite.read_json(tmp_path / "selection.json")
    confirmation = {n: s for n, s in result["summaries"].items() if n != suite.BASELINE}
    assert suite.write_report(tmp_path, selection, confirmation, poor)["status"] == "needs_review"


def test_confirmation_changes_one_factor_and_keeps_binary(tmp_path):
    cfg = base(tmp_path)
    graph, split, gru = suite.confirmation_configs(cfg, suite.SLOW)
    assert graph["model"]["graph"]["seed"] == 1 and graph["task"]["split_seed"] == 0
    assert split["model"]["graph"]["seed"] == 0 and split["task"]["split_seed"] == 2
    for config in (graph, split, gru):
        assert config["task"]["screen_encoding"] == "binary"
        assert config["train"]["steps"] == 20000 and not config["train"]["evaluate_tests"]
    assert graph["train"]["gain_lr_scale"] == 0.1
    assert gru["model"]["name"] == "gru"


def test_dry_run_does_not_write_or_need_cuda(tmp_path, monkeypatch, capsys):
    import sys
    root = tmp_path / "new"
    monkeypatch.setattr(sys, "argv", ["random_baseline", "--device", "cuda", "--root", str(root), "--dry-run"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    suite.main()
    assert not root.exists()
    assert "20000" in capsys.readouterr().out
