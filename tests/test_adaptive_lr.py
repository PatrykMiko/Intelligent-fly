"""Reguła walidacyjna, wznowienie stanu oraz bramka drogiego potwierdzenia."""
import copy
import json

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from experiments import adaptive_lr as suite
from experiments import random_baseline as baseline
from scripts.bit5_diagnostics import summarize as bit_summary
from task import carries
from train.branching import branch_config, file_hash, inspect_parent, prepare_branch
from train.checkpoints import load_checkpoint
from train.train import run
from train.validation_gate import ValidationGate


POLICY = {'threshold': 0.0, 'consecutive': 2, 'min_high_steps': 4,
          'max_high_steps': 8, 'stabilization_steps': 4, 'factor': 0.1}


def config(root):
    return {'name': 'parent', 'seed': 0, 'device': 'cpu', 'out_dir': str(root),
            'task': {'seq_len': 2, 'screen_encoding': 'binary', 'legs_mode': 'teacher', 'split_seed': 0},
            'model': {'name': 'rate', 'inner_steps': 4, 'reset_each_step': True,
                      'graph': {'kind': 'random_layered', 'seed': 0, 'n_input': 4, 'n_sensor': 3,
                                'n_hidden': 8, 'n_hidden_layers': 1, 'motor_per_leg': 1, 'p_ff': 0.8}},
            'train': {'steps': 4, 'batch_size': 2, 'eval_every': 2, 'log_every': 1,
                      'eval_episodes': 2, 'eval_chunk': 8, 'microbatch_size': 4, 'diagnostic_batch_size': 1,
                      'lr': 0.003, 'lr_schedule': 'constant', 'weight_decay': 0.05, 'num_threads': 1,
                      'eval_protocol': 'independent_v2', 'evaluate_tests': False}}


def gate_train(policy=POLICY):
    return {'steps': policy['max_high_steps'] + policy['stabilization_steps'],
            'eval_every': 2, 'validation_gate': policy}


def test_gate_counts_consecutive_only_after_minimum_and_triggers_at_cap():
    policy = POLICY | {'threshold': 0.95, 'max_high_steps': 10}
    gate = ValidationGate(gate_train(policy))
    assert not gate.observe(2, 1.0)  # za wcześnie
    assert not gate.observe(4, 0.95)
    assert not gate.observe(6, 0.94)  # reset serii
    assert not gate.observe(8, 0.96)
    assert gate.observe(10, 0.95)  # ostatni dozwolony krok
    assert gate.state['end_step'] == 14
    assert not gate.observe(12, 0.2)  # brak kolejnej redukcji ani wycofania decyzji
    assert gate.result(14)['stabilization_complete']
    with pytest.raises(ValueError, match='Powtórzona'):
        gate.observe(12, 0.99)
    with pytest.raises(ValueError):
        ValidationGate(gate_train(policy) | {'steps': 11})


def assert_same(a, b):
    for k in a['model']:
        torch.testing.assert_close(a['model'][k], b['model'][k], atol=0, rtol=0)
    assert a['numpy_rng'] == b['numpy_rng']
    torch.testing.assert_close(a['torch_rng'], b['torch_rng'], atol=0, rtol=0)
    assert a['validation_gate'] == b['validation_gate']
    assert a['optimizer']['param_groups'] == b['optimizer']['param_groups']
    for k, state in a['optimizer']['state'].items():
        for field, v in state.items():
            torch.testing.assert_close(v, b['optimizer']['state'][k][field], atol=0, rtol=0)


@pytest.mark.parametrize('stop', [4, 6, 8, 10])
def test_resume_before_at_after_trigger_and_at_final_checkpoint(tmp_path, stop):
    checkpoints = []
    for name in ('full', 'resumed'):
        cfg = config(tmp_path)
        cfg['name'] = name
        cfg['train'].update(gate_train(), lr_schedule='validation_gate')
        if name == 'resumed':
            run(cfg, stop_after=stop)
        result = run(cfg, resume=name == 'resumed')
        assert result['steps'] == 10 and result['validation_gate']['trigger_step'] == 6
        assert result['validation_gate']['stabilization_complete']
        directory = tmp_path / name / 'seed0'
        suite.assess_run(directory, cfg)
        checkpoints.append(load_checkpoint(directory / 'last.pt'))
    assert_same(*checkpoints)


def test_missing_threshold_stops_at_cap_and_does_not_fake_success(tmp_path):
    cfg = config(tmp_path)
    cfg['train'].update(gate_train(POLICY | {'threshold': 1.0}), lr_schedule='validation_gate')
    r = run(cfg)
    assert r['steps'] == 8 and not r['validation_gate']['threshold_reached']
    row = suite.assess_run(tmp_path / 'parent/seed0', cfg)
    assert not row['passed'] and row['stabilization_drawdown'] is None
    ck = load_checkpoint(tmp_path / 'parent/seed0/last.pt')
    assert ck['optimizer']['param_groups'][0]['lr'] == pytest.approx(0.003)


def test_adaptive_fork_equals_fresh_training_and_preserves_parent(tmp_path):
    parent_cfg = config(tmp_path / 'source')
    run(parent_cfg)
    parent = tmp_path / 'source/parent/seed0'
    hashes = {p: file_hash(p) for p in parent.iterdir()}
    cfg, info = branch_config(parent, tmp_path / 'branches', 'adaptive', 8, 1.0, 'cpu', validation_gate=POLICY)
    directory = prepare_branch(parent, cfg, expected_parent=info)
    run(cfg, resume=True)
    fresh = config(tmp_path / 'fresh')
    fresh['train'].update(gate_train(), lr_schedule='validation_gate')
    run(fresh)
    assert_same(load_checkpoint(directory / 'last.pt'), load_checkpoint(tmp_path / 'fresh/parent/seed0/last.pt'))
    assert hashes == {p: file_hash(p) for p in hashes}
    assert prepare_branch(parent, cfg, expected_parent=info) == directory
    suite.assess_run(directory, cfg)


@pytest.mark.parametrize('pass_pilot', [False, True])
def test_suite_gates_confirmations_and_reuses_complete_results(tmp_path, monkeypatch, pass_pilot):
    monkeypatch.setattr(suite, 'GATE', POLICY | {'threshold': 0.0 if pass_pilot else 1.0})
    monkeypatch.setattr(baseline, 'POLICY', baseline.POLICY | {'minimum_steps': 4, 'mean_min': 0,
        'worst_min': 0, 'sd_max': 1, 'tail_drawdown_max': 1, 'best_last_gap_max': 1})
    cfg = config(tmp_path / 'source')
    pairs = []
    for suffix, seed in suite.CASES:
        parent_cfg = copy.deepcopy(cfg)
        parent_cfg.update(name=f'parent_{suffix}', seed=seed)
        run(parent_cfg)
        _, info = inspect_parent(tmp_path / 'source' / parent_cfg['name'] / f'seed{seed}')
        pairs.append({'suffix': suffix, 'seed': seed, 'case': f'{suffix}_seed{seed}', 'parent': info})
    inputs = {'tiny_parent': pairs[0]['parent']['directory']}
    root = tmp_path / 'suite'; root.mkdir()
    result = suite.execute(root, cfg, pairs, 'cpu', 'all', inputs, episodes=2)
    expected = 'random_baseline_ready' if pass_pilot else 'needs_review'
    assert result['status'] == expected
    assert len(list(root.glob('pilot_*/seed*/results.json'))) == 5
    assert len(list(root.glob('confirm_*/seed*/results.json'))) == (15 if pass_pilot else 0)
    assert len(list(root.rglob('best_evaluation.json'))) == (15 if pass_pilot else 0)
    if pass_pilot:
        for name, (g, s) in suite.CONFIRMATIONS.items():
            for seed in suite.SEEDS:
                actual = load_checkpoint(root / name / f'seed{seed}/last.pt')
                assert actual['cfg']['model']['graph']['seed'] == g
                assert actual['cfg']['task']['split_seed'] == s
                assert 'lineage' not in actual  # od zera
    before = {p: p.stat().st_mtime_ns for p in root.rglob('*.pt')}
    assert suite.execute(root, cfg, pairs, 'cpu', 'all', inputs, episodes=2) == result
    assert before == {p: p.stat().st_mtime_ns for p in before}
    # Modyfikacja zapisanej telemetrii nie może zostać przyjęta jako poprawne wznowienie.
    telemetry = root / 'pilot_graph1/seed1/telemetry.csv'
    telemetry.write_text(telemetry.read_text().replace('0.003', '0.009'))
    with pytest.raises(ValueError, match='LR'):
        suite.execute(root, cfg, pairs, 'cpu', 'all', inputs, episodes=2)


def test_bit5_diagnostic_groups_counts_losses_and_empty_groups():
    states = np.array([31, 32, 0, 63])
    ops = np.array([1, 1, -1, -1])
    xs = np.array([1, 1, 1, 1])
    target = torch.zeros(4, 1, 6)
    logits = torch.full_like(target, -5)
    logits[0, 0, 5] = 5  # dokładnie jeden błąd, tylko bit 5
    r = bit_summary(logits, target, states, ops, xs, carries(states, ops, xs))
    assert r['exact'] == 0.75 and r['bit_accuracy'][5] == 0.75
    assert sum(g['n'] for g in r['by_operation_carry']) == 4
    assert sum(g['n'] for g in r['by_carry_run']) == 4
    assert sum(g['n'] for g in r['by_input_bits']) == 4
    assert sum(g['n'] for g in r['by_state']) == 4
    assert sum(g['n'] for g in r['by_x']) == 4
    assert any(g['error'] is None and g['bce'] is None for g in r['by_state'])
    assert r['bit_bce'][5] > r['bit_bce'][0]
    json.dumps(r, allow_nan=False)
