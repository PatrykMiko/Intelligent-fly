"""Testy protokołu, przenośności grafu, optymalizacji Rate i odzyskiwania treningu."""
import copy
import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from graphs import GraphSpec, make_random_layered
from graphs.diagnostics import graph_report
from models import build_model_from_cfg
from models.baselines import LinearModel
from models.rate import RateModel
from task import Splits, TaskConfig, make_batch
from train.checkpoints import load_checkpoint, load_model
from train.evaluation import EVAL_SPLITS, evaluate, exhaustive_sets, make_eval_sets, rollout, to_torch
from train.train import backward_batch, build_optimizer, run


def graph():
    return make_random_layered(n_input=8, n_sensor=6, n_hidden=12, n_hidden_layers=1,
                               motor_per_leg=2, p_ff=0.5, p_rec=0.1, p_fb=0.1)


def cfg(tmp_path):
    return {"name": "tiny", "seed": 7, "device": "cpu", "out_dir": str(tmp_path),
            "task": {"seq_len": 3, "screen_encoding": "binary"},
            "model": {"name": "rate", "inner_steps": 4, "reset_each_step": True,
                      "graph": {"n_input": 8, "n_sensor": 6, "n_hidden": 12, "n_hidden_layers": 1,
                                "motor_per_leg": 2, "p_ff": 0.5}},
            "train": {"steps": 4, "batch_size": 3, "eval_every": 2, "log_every": 1, "eval_episodes": 4,
                      "eval_chunk": 2, "microbatch_size": 4, "lr_schedule": "cosine", "weight_decay": 0.05}}


def legacy_forward(model, screens, legs):
    # Referencja dawnych równań: odtwarzana macierz i sekwencyjne instrukcje.
    g = model.graph
    W = torch.sparse_coo_tensor(torch.tensor(np.stack([g.dst, g.src])),
                               torch.tensor(g.sign * g.mag, dtype=torch.float32), (g.n, g.n),
                               check_invariants=True).coalesce().to(dtype=screens.dtype)
    alpha = model.alpha_logit.sigmoid()
    h = screens.new_zeros(len(screens), g.n)
    outputs = []
    for t in range(screens.shape[1]):
        if model.reset_each_step:
            h = torch.zeros_like(h)
        u = torch.zeros_like(h).index_add(1, model.in_idx, model.W_in(screens[:, t]))
        u = u.index_add(1, model.sens_idx, model.W_sens(legs[:, t])) + model.bias
        for _ in range(model.K):
            h = (1 - alpha) * h + alpha * model.act(model.gain * torch.sparse.mm(W, h.T).T + u)
        output = screens.new_zeros(len(screens), 6).index_add(1, model.motor_leg, h[:, model.motor_all] * model.v)
        outputs.append(output + model.b_out)
    return torch.stack(outputs, 1)


@pytest.mark.parametrize("reset,chunk", [(False, 8), (True, 1), (True, 5), (True, 100)])
def test_cached_flat_rate_matches_legacy_outputs_and_gradients(reset, chunk):
    torch.manual_seed(3)
    model = RateModel(graph(), inner_steps=4, reset_each_step=reset, reset_chunk_size=chunk).double()
    old = copy.deepcopy(model)
    screens, legs = torch.randn(2, 3, 64, dtype=torch.float64), torch.randn(2, 3, 6, dtype=torch.float64)
    actual, expected = model(screens, legs), legacy_forward(old, screens, legs)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward(); expected.square().sum().backward()
    for p, q in zip(model.parameters(), old.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-10, rtol=1e-8)
    assert model.W.dtype == torch.float64 and not model.W.requires_grad


def test_microbatch_matches_full_gradient():
    model = RateModel(graph(), inner_steps=4, reset_each_step=True)
    other = copy.deepcopy(model)
    tc = TaskConfig(seq_len=3)
    batch = to_torch(make_batch(Splits(tc), "train", 3, tc, np.random.default_rng(4)), "cpu")
    a, b = backward_batch(model, batch, 0), backward_batch(other, batch, 4)
    assert a == pytest.approx(b)
    for p, q in zip(model.parameters(), other.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=1e-4)


def test_npz_roundtrip_metadata_hash_unequal_motor_sizes(tmp_path):
    g = graph()
    g.motor_idx[0] = g.motor_idx[0][:1]
    g.meta["source"] = "test fixture"
    g.save(tmp_path / "graph.npz")
    with np.load(tmp_path / "graph.npz", allow_pickle=False) as data:
        assert all(data[k].dtype.kind != "O" for k in data.files)
    recovered = GraphSpec.load(tmp_path / "graph.npz")
    assert recovered.meta == g.meta and recovered.fingerprint() == g.fingerprint()
    recovered.mag[0] *= 0.9
    assert recovered.fingerprint() != g.fingerprint()


def test_graph_reachability_counts_updates():
    g = GraphSpec(8, np.array([0, 1, 2, 3, 4, 5, 6]), np.array([2, 2, 3, 4, 5, 6, 7]),
                  np.ones(7), np.ones(7), np.array([0]), np.array([1]), [np.array([i]) for i in range(2, 8)])
    report = graph_report(g, inner_steps=4)
    assert report["input"][0]["min_updates"] == 2
    assert report["input"][2]["within_inner_steps"] == 1
    assert report["input"][3]["within_inner_steps"] == 0
    assert not report["all_legs_receive_both_inputs"]
    assert graph_report(g, inner_steps=7)["all_legs_receive_both_inputs"]


def test_legacy_eval_reproduces_rng_and_v2_subsets_are_independent():
    tc = TaskConfig(seq_len=3)
    splits = Splits(tc)
    actual = make_eval_sets(splits, tc, 4, "cpu")
    rng = np.random.default_rng(12345)
    for split in EVAL_SPLITS:
        expected = make_batch(splits, split, 4, tc, rng)
        np.testing.assert_array_equal(actual[split]["screens"], expected["screens"])
    full = make_eval_sets(splits, tc, 4, "cpu", "independent_v2")
    one = make_eval_sets(splits, tc, 4, "cpu", "independent_v2", selected=("test_x",))
    for key in one["test_x"]:
        torch.testing.assert_close(one["test_x"][key], full["test_x"][key])


class BinaryOracle(LinearModel):
    def forward(self, screens, legs):
        weights = 2 ** torch.arange(6, device=screens.device)
        states = (legs * weights).sum(-1).long()
        x = (screens[..., :6] * weights).sum(-1).long()
        op = 1 - 2 * screens[..., 6].long()
        target = (states + op * x) % 64
        bits = (target[..., None] >> torch.arange(6, device=screens.device)) & 1
        return bits.float() * 40 - 20


def test_exhaustive_covers_each_heldout_triple_once_and_oracle_is_correct():
    tc = TaskConfig(screen_encoding="binary")
    sp = Splits(tc)
    model = BinaryOracle()
    sets = exhaustive_sets(sp, tc, model)
    for split, data in sets.items():
        assert len(data["screens"]) == sp.criteria[split].sum()
        inputs = torch.cat([data["screens"], data["legs_in"]], -1).reshape(len(data["screens"]), -1)
        assert len(torch.unique(inputs, dim=0)) == len(inputs)
        assert evaluate(model, data)["exact"] == 1


def test_rollout_oracle_and_persistent_error():
    tc = TaskConfig(screen_encoding="binary", seq_len=4)
    b = to_torch(make_batch(Splits(tc), "test_pairs", 8, tc, np.random.default_rng(3)), "cpu")
    good = rollout(BinaryOracle(), b, chunk=3)
    assert good["episode_exact"] == 1 and good["mean_correct_prefix"] == 4

    class WrongFirstBit(BinaryOracle):
        calls = 0

        def forward(self, screens, legs):
            logits = super().forward(screens, legs)
            if self.calls == 0:
                logits[..., 0] *= -1
            self.calls += 1
            return logits

    bad = rollout(WrongFirstBit(), b)
    assert bad["episode_exact"] == 0 and bad["final_state_exact"] == 0
    assert bad["mean_correct_prefix"] == 0


def test_evaluate_rejects_empty_mask_and_restores_mode():
    tc = TaskConfig(seq_len=2)
    b = to_torch(make_batch(Splits(tc), "train", 2, tc, np.random.default_rng(0)), "cpu")
    b["measure"][:] = False
    model = LinearModel().train()
    with pytest.raises(ValueError, match="measure"):
        evaluate(model, b)
    assert model.training


def test_optimizer_separate_gain_lr_and_freeze():
    m = RateModel(graph())
    opt = build_optimizer(m, {"lr": 0.003, "gain_lr_scale": 0.1, "dynamics_lr_scale": 0.5, "weight_decay": 0.05})
    lr = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
    assert lr[id(m.gain)] == pytest.approx(0.0003)
    assert lr[id(m.alpha_logit)] == pytest.approx(0.0015)
    assert lr[id(m.W_in.weight)] == pytest.approx(0.003)
    frozen = RateModel(graph(), train_gain=False)
    ids = {id(p) for g in build_optimizer(frozen, {}).param_groups for p in g["params"]}
    assert id(frozen.gain) not in ids


def test_resume_matches_uninterrupted_and_tests_are_deferred(tmp_path):
    first, second = cfg(tmp_path / "full"), cfg(tmp_path / "resumed")
    expected = run(first)
    assert run(second, stop_after=2)["status"] == "interrupted"
    actual = run(second, resume=True)
    assert expected["best"] == actual["best"] and expected["final"] == actual["final"]
    assert set(actual["final"]) == {"val"}
    for key in ("last.pt", "best.pt"):
        a = load_checkpoint(tmp_path / "full/tiny/seed7" / key)
        b = load_checkpoint(tmp_path / "resumed/tiny/seed7" / key)
        assert a["step"] == b["step"]
        for name in a["model"]:
            torch.testing.assert_close(a["model"][name], b["model"][name], atol=0, rtol=0)
    directory = tmp_path / "resumed/tiny/seed7"
    rows = list(csv.DictReader((directory / "metrics.csv").open()))
    assert {r["split"] for r in rows} == {"val", "train_batch"}
    assert len([r for r in rows if r["split"] == "val"]) == 2
    telemetry = list(csv.DictReader((directory / "telemetry.csv").open()))
    assert len(telemetry) == 2 and float(telemetry[-1]["grad_norm"]) >= 0
    assert 0 <= float(telemetry[-1]["saturation"]) <= 1


def test_checkpoint_uses_snapshot_and_detects_corrupt_graph(tmp_path):
    config = cfg(tmp_path)
    run(config)
    path = tmp_path / "tiny/seed7/best.pt"
    ck = load_checkpoint(path)
    ck["cfg"]["model"]["graph"] = {"kind": "does_not_exist"}
    torch.save(ck, path)
    model, _ = load_model(path)
    assert isinstance(model, RateModel)
    graph_path = path.parent / "graph.npz"
    g = GraphSpec.load(graph_path)
    g.mag[0] *= 0.5
    g.save(graph_path)
    with pytest.raises(ValueError, match="hash"):
        load_model(path)


def test_nonfinite_gradient_leaves_valid_checkpoint_and_failure(tmp_path, monkeypatch):
    import train.train as training
    config = cfg(tmp_path)
    model = build_model_from_cfg(config)
    model.gain.register_hook(lambda grad: grad * float("nan"))
    monkeypatch.setattr(training, "build_model_from_cfg", lambda _: model)
    with pytest.raises(RuntimeError, match="non-finite"):
        run(config)
    directory = tmp_path / "tiny/seed7"
    assert json.loads((directory / "failure.json").read_text())["step"] == 1
    assert load_checkpoint(directory / "last.pt")["step"] == 0
    assert not (directory / "results.json").exists()


def test_reset_with_init_only_rejected(tmp_path):
    config = cfg(tmp_path)
    config["task"]["legs_mode"] = "init_only"
    with pytest.raises(ValueError, match="pamięć"):
        build_model_from_cfg(config)


def test_suite_selection_ignores_test_scores_and_keeps_weak_seeds(tmp_path):
    from experiments.preconnectome import VARIANTS, SEEDS, selection
    values = {"rate_const10k": [0.8] * 5, "rate_cos10k": [0.7, 0.99, 0.99, 0.99, 0.99],
              "rate_cos10k_lr001": [0.81] * 5}
    for name in VARIANTS:
        for seed in SEEDS:
            directory = tmp_path / name / f"seed{seed}"
            directory.mkdir(parents=True)
            result = {"status": "complete", "seed": seed, "best": {"val": {"exact": values[name][seed]}},
                      "final": {"test_pairs": {"exact": 1 if name == "rate_cos10k" else 0}}}
            (directory / "results.json").write_text(json.dumps(result))
    assert selection(tmp_path)["selected"] == "rate_cos10k_lr001"
    (tmp_path / "rate_cos10k/seed3/results.json").unlink()
    with pytest.raises(ValueError, match="Brakuje"):
        selection(tmp_path)


def test_entire_suite_small_fixture_is_repeatable(tmp_path, monkeypatch):
    import sys
    from experiments import preconnectome as suite
    original_load = suite.load_config

    def tiny_load(path, *args, **kwargs):
        loaded = original_load(path, *args, **kwargs)
        if str(path).endswith("rate_stable.yaml"):
            loaded["model"]["graph"].update(n_input=8, n_sensor=6, n_hidden=8, n_hidden_layers=1,
                                           motor_per_leg=1, p_ff=0.5, p_rec=0.1, p_fb=0.1)
            loaded["model"]["inner_steps"] = 4
            loaded["task"]["seq_len"] = 2
        return loaded

    monkeypatch.setattr(suite, "load_config", tiny_load)
    monkeypatch.setattr(sys, "argv", ["preconnectome", "--stage", "all", "--root", str(tmp_path), "--device", "cpu",
                                     "--steps", "2", "--episodes", "2", "--test-episodes", "2", "--microbatch", "16"])
    suite.main()
    report = json.loads((tmp_path / "readiness.json").read_text())
    assert report["status"] == "needs_review" and not report["checks"]["full_training_budget"]
    assert report["checks"]["complete_seeds"] and report["checks"]["control_smoke"]
    files = list(tmp_path.glob("*/seed*/best.pt"))
    assert len(files) == 35  # 3 warianty + 4 potwierdzenia, każde po 5 ziaren
    before = {str(p): p.stat().st_mtime_ns for p in files}
    suite.main()
    assert before == {str(p): p.stat().st_mtime_ns for p in files}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA niedostępna")
def test_cached_rate_cuda_matches_cpu_forward_and_backward():
    torch.manual_seed(0)
    cpu = RateModel(graph(), inner_steps=4, reset_each_step=True)
    gpu = copy.deepcopy(cpu).cuda()
    screens, legs = torch.randn(2, 3, 64), torch.randn(2, 3, 6)
    a, b = cpu(screens, legs), gpu(screens.cuda(), legs.cuda())
    torch.testing.assert_close(a, b.cpu(), atol=2e-5, rtol=2e-4)
    a.square().sum().backward(); b.square().sum().backward()
    for p, q in zip(cpu.parameters(), gpu.parameters()):
        torch.testing.assert_close(p.grad, q.grad.cpu(), atol=2e-4, rtol=2e-3)


@pytest.mark.parametrize("kw", [{"seq_len": 0}, {"held_x": 64}, {"screen_noise": -1},
                                {"val_frac": 0.7, "test_frac": 0.4}])
def test_invalid_task_configuration_is_rejected(kw):
    with pytest.raises(ValueError):
        TaskConfig(**kw)


def test_final_tests_match_best_checkpoint_and_legacy_rate_loads(tmp_path):
    from scripts.eval_checkpoints import eval_run
    config = cfg(tmp_path)
    config["train"]["evaluate_tests"] = True
    result = run(config)
    directory = tmp_path / "tiny/seed7"
    report = eval_run(directory, device="cpu", detailed=True, chunk=config["train"]["eval_chunk"])
    assert result["best"] == report["metrics"]
    assert set(result["final"]) == set(EVAL_SPLITS)
    # Historyczny checkpoint: bez grafu i optymalizatora, same parametry + config.
    model = build_model_from_cfg(config)
    torch.save({"model": model.state_dict(), "cfg": config, "step": 1}, directory / "legacy.pt")
    restored, _ = load_model(directory / "legacy.pt")
    s, l = torch.randn(2, 3, 64), torch.randn(2, 3, 6)
    torch.testing.assert_close(model(s, l), restored(s, l))
