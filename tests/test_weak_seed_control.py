"""Kontrola jest sparowana, ma tylko pięć biegów i nie modyfikuje zapisanych niskich LR."""
import json

import pytest

torch = pytest.importorskip("torch")
from experiments import weak_seed_control as suite
from train.branching import branch_config, file_hash, prepare_branch
from train.train import load_config, run


def fixture_source(root, monkeypatch):
    monkeypatch.setattr(suite, "MIN_PARENT_STEPS", 4)
    monkeypatch.setattr(suite, "EXTRA_STEPS", 4)
    for suffix, seed in suite.CASES:
        cfg = load_config("experiments/configs/rate_stable.yaml")
        cfg.update(name=f"warmup_{suffix}", seed=seed, out_dir=str(root), device="cpu")
        cfg["task"].update(seq_len=2, screen_encoding="binary", split_seed=2 if suffix == "split2" else 0)
        cfg["model"]["inner_steps"] = 4
        cfg["model"]["graph"].update(seed=1 if suffix == "graph1" else 0,
            n_input=4, n_sensor=3, n_hidden=8, n_hidden_layers=1, motor_per_leg=1, p_ff=0.8)
        cfg["train"].update(steps=4, batch_size=2, eval_every=2, log_every=1, eval_episodes=2,
            eval_chunk=8, microbatch_size=4, diagnostic_batch_size=1, lr_schedule="constant", num_threads=1)
        run(cfg)
        parent = root / cfg["name"] / f"seed{seed}"
        low, _ = branch_config(parent, root, f"confirm_{suffix}", 4, 0.1, "cpu")
        prepare_branch(parent, low)
        run(low, resume=True)
    return [suite.inspect_pair(root, suffix, seed) for suffix, seed in suite.CASES]


def test_exact_five_controls_resume_cache_and_readonly_references(tmp_path, monkeypatch):
    source = tmp_path / "source"
    pairs = fixture_source(source, monkeypatch)
    before = {p: file_hash(p) for p in source.rglob("*") if p.is_file()}
    root = tmp_path / "controls"; root.mkdir()
    # Przerwanie pierwszej nowej gałęzi przed końcem.
    pair = pairs[0]
    cfg, _ = branch_config(pair["parent"]["directory"], root, f"control_{pair['suffix']}", 4, 1.0, "cpu")
    prepare_branch(pair["parent"]["directory"], cfg, expected_parent=pair["parent"])
    run(cfg, resume=True, stop_after=6)
    result = suite.execute(source, root, pairs, "cpu")
    assert result["status"] == "diagnostic_complete" and not result["connectome_ready"]
    assert len(list(root.glob("*/seed*/results.json"))) == 5
    assert not list(root.rglob("best_evaluation.json"))
    assert len(list((root / "evaluations").glob("*.json"))) == 10
    for row in result["rows"]:
        for key in ("high_diagnostics", "low_diagnostics"):
            assert set(row[key]) == {"best.pt", "last.pt"}
            assert all(set(m) == {"train", "val"} for m in row[key].values())
    completed = {p: p.stat().st_mtime_ns for p in root.glob("*/seed*/last.pt")}
    caches = {p: p.stat().st_mtime_ns for p in (root / "evaluations").glob("*.json")}
    assert suite.execute(source, root, pairs, "cpu") == result
    assert completed == {p: p.stat().st_mtime_ns for p in completed}
    assert caches == {p: p.stat().st_mtime_ns for p in caches}
    assert before == {p: file_hash(p) for p in before}


def test_mismatched_reference_rejected_before_training(tmp_path, monkeypatch):
    source = tmp_path / "source"
    pairs = fixture_source(source, monkeypatch)
    ref = source / "confirm_graph1/seed1/parent.json"
    d = json.loads(ref.read_text()); d["parent"]["files"]["last.pt"] = "wrong-parent"
    ref.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="Nieporównywalny"):
        suite.inspect_pair(source, "graph1", 1)
    root = tmp_path / "controls"; root.mkdir()
    with pytest.raises(ValueError):
        suite.execute(source, root, pairs, "cpu")
    assert not list(root.iterdir())


def test_dry_run_never_writes_and_rejects_source_root_overlap(tmp_path, monkeypatch):
    import sys
    source = tmp_path / "source"
    fixture_source(source, monkeypatch)
    root = tmp_path / "control"
    monkeypatch.setattr(sys, "argv", ["weak_seed_control", "--source", str(source), "--root", str(root),
                                     "--device", "cuda", "--dry-run"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    suite.main()
    assert not root.exists()
    monkeypatch.setattr(sys, "argv", ["weak_seed_control", "--source", str(source), "--root", str(source), "--dry-run"])
    with pytest.raises(SystemExit):
        suite.main()
