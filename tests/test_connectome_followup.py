"""Explicit diagnostic branching, immutable lineage, full-batch comparison."""
import json

import pytest
import torch

from experiments import connectome_diagnostics as d
from experiments import connectome_followup as f
from experiments.connectome_pilot import configuration
from graphs import make_random_layered
from graphs.connectome import file_sha256
from train.checkpoints import atomic_save, load_checkpoint
from train.train import run


def source_run(tmp_path, monkeypatch, device):
    monkeypatch.setitem(d.PROTOCOL, 'eval_every', 5)
    g = make_random_layered(seed=3, n_input=3, n_sensor=3, n_hidden=8,
                           n_hidden_layers=1, motor_per_leg=1, p_ff=1, p_rec=0, p_fb=0)
    g.save(tmp_path / 'graph.npz')
    cfg = configuration(tmp_path / 'graph.npz', tmp_path / 'pilot', device=device, steps=2, batch=4)
    cfg['train'].update(eval_every=1, checkpoint_every=1, eval_episodes=2, num_threads=1, progress=False)
    run(cfg)
    parent = tmp_path / 'pilot' / cfg['name'] / 'seed0'
    source = tmp_path / 'source'
    d.run_diagnostics(parent, source, device, steps=10)
    return parent, source


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_branch_matches_uninterrupted_and_resumes_without_mutating_source(tmp_path, monkeypatch, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    parent, source = source_run(tmp_path, monkeypatch, device)
    original = {p.name: file_sha256(p) for p in source.iterdir() if p.is_file()}
    root = tmp_path / 'followup'
    f.prepare(source, root, device, 20, 900)
    paused = d.run_diagnostics(parent, root / 'fit', device, steps=20, continuation=source, stop_after=15)
    assert paused == {'status': 'paused', 'step': 15}
    result = d.run_diagnostics(parent, root / 'fit', device, steps=20, continuation=source)
    d.run_diagnostics(parent, tmp_path / 'uninterrupted', device, steps=20)
    actual = load_checkpoint(root / 'fit/last.pt')
    expected = load_checkpoint(tmp_path / 'uninterrupted/last.pt')
    for k in actual['model']:
        torch.testing.assert_close(actual['model'][k], expected['model'][k], atol=0, rtol=0)
    for k, v in actual['optimizer']['state'].items():
        for name, tensor in v.items():
            torch.testing.assert_close(tensor, expected['optimizer']['state'][k][name], atol=0, rtol=0)
    assert actual['history'] == expected['history']
    assert result['additional_steps'] == 10 and result['continuation_start']['step'] == 10
    assert original == {p.name: file_sha256(p) for p in source.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match='Inny kod/protokół'):
        f.prepare(source, root, device, 30, 900)
    with pytest.raises(ValueError, match='osobny katalog'):
        f.prepare(source, source, device, 20, 900)
    state = load_checkpoint(source / 'last.pt')
    state['step'] -= 1
    atomic_save(state, source / 'last.pt')
    with pytest.raises(ValueError, match='Niezgodna'):
        f.prepare(source, tmp_path / 'bad', device, 20, 900)


def test_benchmark_retains_batch_compares_gradients_and_caches(tmp_path, monkeypatch):
    parent, source = source_run(tmp_path, monkeypatch, 'cpu')
    root = tmp_path / 'followup'
    result = f.benchmark(source, root, 'cpu', 20, 900)
    assert result['instructions_per_update'] == 64  # 4 episodes, not 32 examples
    assert result['gradient_equivalent']
    assert [r['chunk'] for r in result['rows']] == [32, 128]
    assert all(len(r['step_seconds_samples']) == 3 for r in result['rows'])
    assert f.benchmark(source, root, 'cpu', 20, 900) == result
    d.run_diagnostics(parent, root / 'fit', 'cpu', steps=20, continuation=source)
    f.report(root)
    assert json.loads((root / 'results.json').read_text())['status'] == 'followup_complete'
    assert 'krok 10' in (root / 'report.md').read_text()
