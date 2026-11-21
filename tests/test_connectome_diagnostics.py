"""Train-only data isolation, real gradients, lineage and exact resume."""
import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from experiments import connectome_diagnostics as diagnostic
from experiments.connectome_pilot import configuration
from graphs import make_random_layered
from graphs.connectome import file_sha256
from models import build_model_from_cfg
from task import Splits, TaskConfig, to_bits
from train.checkpoints import load_checkpoint
from train.train import run


def parent_run(tmp_path):
    graph = make_random_layered(seed=3, n_input=3, n_sensor=3, n_hidden=8,
                               n_hidden_layers=1, motor_per_leg=1, p_ff=1, p_rec=0, p_fb=0)
    path = tmp_path / 'graph.npz'
    graph.save(path)
    cfg = configuration(path, tmp_path / 'parent', device='cpu', steps=2, batch=2)
    cfg['train'].update(eval_every=1, checkpoint_every=1, eval_episodes=2, num_threads=1, progress=False)
    run(cfg)
    return tmp_path / 'parent' / cfg['name'] / 'seed0', cfg


def test_grid_and_probe_exclusively_train():
    task = TaskConfig(screen_encoding='binary')
    cases = diagnostic.select_cases(task)
    assert cases == diagnostic.select_cases(task)
    fixed = np.asarray(cases['fixed'])
    assert len(set(map(tuple, fixed))) == 32
    assert len(set(fixed[:, 0])) == 4 and len(set(fixed[:, 1])) == 8
    assert not set(map(tuple, fixed)) & set(map(tuple, cases['probe']))
    splits = Splits(task)
    for group in cases.values():
        s, m = np.asarray(group).T
        assert splits.criteria['train'][s, m].all()
        for split in ('val', 'test_pairs', 'test_x', 'test_states'):
            assert not splits.criteria[split][s, m].any()
        batch = diagnostic.batch_from_cases(group, task)
        np.testing.assert_array_equal(batch['targets'][:, 0], to_bits(splits.next_state[s, m]))


def test_diagnostic_gradients_match_whole_batch_and_preserve_weights(tmp_path):
    _, cfg = parent_run(tmp_path)
    model = build_model_from_cfg(cfg)
    task = TaskConfig(**cfg['task'])
    data = diagnostic.batch_from_cases(diagnostic.select_cases(task)['probe'], task)
    before = copy.deepcopy(model.state_dict())
    F.binary_cross_entropy_with_logits(model(data['screens'], data['legs_in']), data['targets']).backward()
    reference = {k: float(p.grad.norm()) for k, p in model.named_parameters()}
    result = diagnostic.input_diagnostics(model, data, lambda *args, **kwargs: None)
    for k, p in model.named_parameters():
        assert result['parameter_gradients'][k]['norm'] == pytest.approx(reference[k], rel=2e-5, abs=1e-7)
        assert p.grad is None
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)
    assert result['input_gradient_rms']['screens'] > 0
    assert result['input_gradient_rms']['legs_in'] > 0
    assert result['metrics']['original']['mean_abs_logit_change_by_bit'] == [0] * 6


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_exact_resume_and_parent_immutable(tmp_path, monkeypatch, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    monkeypatch.setitem(diagnostic.PROTOCOL, 'eval_every', 5)
    parent, _ = parent_run(tmp_path)
    hashes = {p.name: file_sha256(p) for p in parent.iterdir() if p.is_file()}
    full, resumed = tmp_path / 'full', tmp_path / 'resumed'
    result = diagnostic.run_diagnostics(parent, full, device, steps=10)
    partial = diagnostic.run_diagnostics(parent, resumed, device, steps=10, stop_after=5)
    assert partial == {'status': 'paused', 'step': 5}
    result2 = diagnostic.run_diagnostics(parent, resumed, device, steps=10)
    a, b = load_checkpoint(full / 'last.pt'), load_checkpoint(resumed / 'last.pt')
    for k in a['model']:
        torch.testing.assert_close(a['model'][k], b['model'][k], rtol=0, atol=0)
    for key, state in a['optimizer']['state'].items():
        for name, value in state.items():
            torch.testing.assert_close(value, b['optimizer']['state'][key][name], rtol=0, atol=0)
    assert a['history'] == b['history']
    assert result['final_fixed'] == result2['final_fixed']
    assert result2['status'] == 'diagnostic_complete'
    assert hashes == {p.name: file_sha256(p) for p in parent.iterdir() if p.is_file()}
    assert diagnostic.run_diagnostics(parent, resumed, device, steps=10) == result2
    with pytest.raises(ValueError, match='Inny kod/protokół'):
        diagnostic.run_diagnostics(parent, resumed, device, steps=20)
    with pytest.raises(ValueError, match='poza katalogiem'):
        diagnostic.run_diagnostics(parent, parent / 'child', device, steps=10)


def test_memorization_requires_three_sustained_checks():
    h = [{'step': 0, 'fixed': {'exact': 1.0}}]
    for step in (25, 50):
        h.append({'step': step, 'fixed': {'exact': 1.0}})
    assert not diagnostic.memorized(h)
    h.append({'step': 75, 'fixed': {'exact': 0.96}})
    assert diagnostic.memorized(h)
    h.append({'step': 100, 'fixed': {'exact': 0.94}})
    assert not diagnostic.memorized(h)
