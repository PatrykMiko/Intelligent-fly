"""Kontynuacje muszą zachować optimizer/RNG, chronić rodzica i nie ukrywać degradacji."""
import copy
import csv
import json

import pytest

torch = pytest.importorskip("torch")
from experiments import late_stabilization as suite
from experiments import random_baseline as baseline
from train.branching import branch_config, file_hash, inspect_parent, prepare_branch
from train.checkpoints import atomic_save, load_checkpoint
from train.train import run


def config(root, seed=0, steps=4):
    return {"name": "parent", "seed": seed, "device": "cpu", "out_dir": str(root),
            "task": {"seq_len": 2, "screen_encoding": "binary", "legs_mode": "teacher",
                     "split_seed": 0},
            "model": {"name": "rate", "inner_steps": 4, "reset_each_step": True,
                      "graph": {"kind": "random_layered", "seed": 0, "n_input": 4, "n_sensor": 3,
                                "n_hidden": 8, "n_hidden_layers": 1, "motor_per_leg": 1, "p_ff": 0.8}},
            "train": {"steps": steps, "batch_size": 2, "eval_every": 2, "log_every": 1,
                      "eval_episodes": 2, "eval_chunk": 8, "microbatch_size": 4, "diagnostic_batch_size": 1,
                      "lr": 0.003, "lr_schedule": "constant", "weight_decay": 0.05, "num_threads": 1,
                      "eval_protocol": "independent_v2", "evaluate_tests": False}}


def make_parent(root, seed=0):
    run(config(root, seed))
    return root / "parent" / f"seed{seed}"


def assert_state_equal(a, b):
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], atol=0, rtol=0)
    assert a["numpy_rng"] == b["numpy_rng"]
    torch.testing.assert_close(a["torch_rng"], b["torch_rng"], atol=0, rtol=0)
    for p, state in a["optimizer"]["state"].items():
        for key, value in state.items():
            torch.testing.assert_close(value, b["optimizer"]["state"][p][key], atol=0, rtol=0)


def test_control_branch_matches_uninterrupted_training_and_preserves_parent(tmp_path):
    parent = make_parent(tmp_path / "source")
    before = {p.name: file_hash(p) for p in parent.iterdir()}
    cfg, info = branch_config(parent, tmp_path / "branches", "control", 4, 1.0, "cpu")
    branch = prepare_branch(parent, cfg, expected_parent=info)
    run(cfg, resume=True)
    run(config(tmp_path / "full", steps=8))
    actual = load_checkpoint(branch / "last.pt")
    expected = load_checkpoint(tmp_path / "full/parent/seed0/last.pt")
    assert_state_equal(actual, expected)
    assert actual["lineage"]["parent"] == info
    assert json.loads((branch / "results.json").read_text())["lineage"]["start_step"] == 4
    assert before == {p.name: file_hash(p) for p in parent.iterdir()}


def test_lower_lr_only_changes_lr_and_best_restarts_at_parent_last(tmp_path):
    parent = make_parent(tmp_path / "source")
    ck = load_checkpoint(parent / "last.pt")
    # Historyczny best nie może zostać wybrany jako wynik nowej fazy.
    ck["best_val_exact"] = 0.999
    ck["best_metrics"]["val"]["exact"] = 0.999
    atomic_save(ck, parent / "last.pt")
    cfg, info = branch_config(parent, tmp_path / "branches", "low", 4, 0.1, "cpu")
    branch = prepare_branch(parent, cfg, expected_parent=info)
    child = load_checkpoint(branch / "initial.pt")
    assert_state_equal(ck, child)
    assert child["optimizer"]["param_groups"][0]["lr"] == pytest.approx(0.0003)
    assert child["best_val_exact"] == ck["last_eval"]["val"]["exact"]
    assert child["best_step"] == 4
    initial_hash = file_hash(branch / "initial.pt")
    assert prepare_branch(parent, cfg, expected_parent=info) == branch
    assert initial_hash == file_hash(branch / "initial.pt")
    bad = copy.deepcopy(cfg); bad["task"]["split_seed"] = 2
    with pytest.raises(ValueError, match="wyłącznie"):
        prepare_branch(parent, bad)
    (parent / "environment.json").write_text((parent / "environment.json").read_text() + "\n")
    with pytest.raises(ValueError, match="Rodzic zmienił"):
        prepare_branch(parent, cfg, expected_parent=info)


def test_interrupted_branch_resumes_exactly_and_keeps_initial_row(tmp_path):
    parent = make_parent(tmp_path / "source")
    paths = []
    for name, interrupted in [("full", False), ("resumed", True)]:
        cfg, _ = branch_config(parent, tmp_path / "branches", name, 4, 0.1, "cpu")
        paths.append(prepare_branch(parent, cfg))
        if interrupted:
            assert run(cfg, resume=True, stop_after=6)["status"] == "interrupted"
        run(cfg, resume=True)
    assert_state_equal(load_checkpoint(paths[0] / "last.pt"), load_checkpoint(paths[1] / "last.pt"))
    with (paths[1] / "metrics.csv").open() as f:
        vals = [int(r["step"]) for r in csv.DictReader(f) if r["split"] == "val"]
    assert vals == [4, 6, 8]


def test_tiny_series_stops_before_tests_and_does_not_repeat_training(tmp_path):
    source = tmp_path / "source"
    for seed in suite.SEEDS:
        make_parent(source, seed)
    parent_dir = source / "parent"
    parents = suite.parent_set(parent_dir)
    root = tmp_path / "branches"; root.mkdir()
    result = suite.execute(root, parent_dir, parents, 2, "cpu", 2)
    assert result["status"] == "needs_review"
    assert len(list(root.glob("*/seed*/initial.pt"))) == 10
    assert not list(root.glob("*/seed*/best_evaluation.json"))
    assert not result["summaries"]["continue_lr003"]["checks"]["full_continuation_budget"]
    before = {p: p.stat().st_mtime_ns for p in root.glob("*/seed*/last.pt")}
    assert suite.execute(root, parent_dir, parents, 2, "cpu", 2) == result
    assert before == {p: p.stat().st_mtime_ns for p in before}


def test_full_confirmation_path_uses_two_phase_training_and_caches_evaluation(tmp_path, monkeypatch):
    # Tylko test przepływu: miniaturowe modele, jawnie łagodniejsze progi.
    monkeypatch.setattr(baseline, "POLICY", baseline.POLICY | {"minimum_steps": 4, "mean_min": 0,
                        "worst_min": 0, "sd_max": 1, "tail_drawdown_max": 1, "best_last_gap_max": 1})
    monkeypatch.setattr(suite, "MIN_PARENT_STEPS", 4)
    monkeypatch.setattr(suite, "MIN_EXTRA_STEPS", 2)
    source = tmp_path / "source"
    for seed in suite.SEEDS:
        make_parent(source, seed)
    parents = suite.parent_set(source / "parent")
    root = tmp_path / "branches"; root.mkdir()
    result = suite.execute(root, source / "parent", parents, 2, "cpu", 2)
    assert result["status"] == "random_baseline_ready"
    assert len(result["evaluations"]) == 4
    assert len(list(root.glob("*/seed*/last.pt"))) == 35  # 10 wyboru + 10 warmup + 10 kontynuacji + 5 GRU
    for name in ("confirm_graph1", "confirm_split2"):
        r = json.loads((root / name / "seed0/results.json").read_text())
        assert r["steps"] == 6 and r["lineage"]["start_step"] == 4
    assert result["summaries"]["confirm_graph1"]["diagnostics"][0]["telemetry_finite"]
    files = list(root.glob("*/seed*/best_evaluation.json"))
    before = {p: p.stat().st_mtime_ns for p in files}
    assert suite.execute(root, source / "parent", parents, 2, "cpu", 2) == result
    assert before == {p: p.stat().st_mtime_ns for p in files}


def test_parent_initial_point_is_included_in_drawdown(tmp_path, monkeypatch):
    # Nagły spadek zaraz po rozwidleniu ma być wykryty, nawet jeśli dalej jest płasko.
    from experiments.preconnectome import configuration
    root = tmp_path / "branches"; root.mkdir()
    for seed in suite.SEEDS:
        parent = make_parent(tmp_path / "source", seed)
        cfg, _ = branch_config(parent, root, "low", 2, 0.1, "cpu")
        d = prepare_branch(parent, cfg)
        run(cfg, resume=True)
        with (d / "metrics.csv").open() as f:
            reader = csv.DictReader(f); fields = reader.fieldnames; rows = list(reader)
        for row in rows:
            if row['split'] == 'val': row['exact'] = 0.9 if int(row['step']) == 4 else 0.1
        with (d / "metrics.csv").open('w', newline='') as f:
            w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)
        r = json.loads((d / "results.json").read_text())
        r['best']['val']['exact'],r['final']['val']['exact'] = 0.9,0.1
        (d / "results.json").write_text(json.dumps(r))
    result = baseline.assess(root, configuration(cfg, 'low', 0), start_step=4)
    assert result['diagnostics'][0]['tail_drawdown'] == pytest.approx(0.8)
    assert not result['checks']['tail_stable']
