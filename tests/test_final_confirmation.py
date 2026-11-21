"""Redukcja przy limicie, jej przyczyna, dokładne wznowienie i komplet 15 potwierdzeń."""
import json
import sys

import pytest

torch = pytest.importorskip('torch')
from experiments import final_confirmation as suite
from experiments import random_baseline as baseline
from experiments.adaptive_lr import assess_run
from train.checkpoints import load_checkpoint
from train.train import run, source_fingerprint
from train.validation_gate import ValidationGate
from tests.test_adaptive_lr import POLICY, assert_same, config, gate_train


def test_limit_forces_reduction_without_claiming_validation_threshold():
    policy = POLICY | {'threshold': 0.95, 'reduce_at_limit': True}
    gate = ValidationGate(gate_train(policy))
    for step in (2, 4, 6):
        assert not gate.observe(step, 0.5)
    assert gate.observe(8, 0.5)
    assert gate.state['trigger_reason'] == 'budget_limit' and gate.state['end_step'] == 12
    assert not gate.result(12)['threshold_reached'] and gate.result(12)['stabilization_complete']
    assert not gate.observe(10, 0.99)
    assert not gate.observe(12, 0.99)
    assert gate.state['trigger_reason'] == 'budget_limit'  # nie zmieniaj powodu po fakcie
    # Gdy oba warunki spełnione jednocześnie, pierwszeństwo ma osiągnięcie jakości.
    gate = ValidationGate(gate_train(policy))
    for step, val in ((2, 0.5), (4, 0.5), (6, 0.96)):
        assert not gate.observe(step, val)
    assert gate.observe(8, 0.95)
    assert gate.state['trigger_reason'] == 'validation' and gate.result(12)['threshold_reached']
    with pytest.raises(ValueError):
        ValidationGate(gate_train(policy | {'reduce_at_limit': 'yes'}))
    with pytest.raises(ValueError, match='przyczyny'):
        ValidationGate(gate_train(policy), {'trigger_step': None})


@pytest.mark.parametrize('threshold,reason,end', [(1.0, 'budget_limit', 12), (0.0, 'validation', 10)])
@pytest.mark.parametrize('stop', [4, 6, 8, 10])
def test_resume_before_at_and_after_reduction(tmp_path, threshold, reason, end, stop):
    policy = POLICY | {'threshold': threshold, 'reduce_at_limit': True}
    checkpoints = []
    for name in ('full', 'resumed'):
        cfg = config(tmp_path)
        cfg['name'] = name
        cfg['train'].update(gate_train(policy), lr_schedule='validation_gate')
        if name == 'resumed':
            run(cfg, stop_after=stop)
        result = run(cfg, resume=name == 'resumed')
        assert result['steps'] == end
        assert result['validation_gate']['trigger_reason'] == reason
        assert result['validation_gate']['threshold_reached'] == (reason == 'validation')
        ck = load_checkpoint(tmp_path / name / 'seed0/last.pt')
        assert ck['optimizer']['param_groups'][0]['lr'] == pytest.approx(0.0003)
        checkpoints.append(ck)
        summary = assess_run(tmp_path / name / 'seed0', cfg)
        assert summary['checks']['reduction_executed'] and summary['checks']['stabilization_complete']
        assert 'threshold_reached' not in summary['checks']
        assert summary['trigger_reason'] == reason
    assert_same(*checkpoints)


@pytest.mark.parametrize('pass_quality', [True, False])
def test_exactly_fifteen_from_zero_freeze_selection_before_tests_and_cache(tmp_path, monkeypatch, pass_quality):
    monkeypatch.setattr(suite, 'GATE', POLICY | {'threshold': 1.0, 'reduce_at_limit': True})
    monkeypatch.setattr(baseline, 'POLICY', baseline.POLICY | {'minimum_steps': 4, 'mean_min': 0,
        'worst_min': 0 if pass_quality else 1, 'sd_max': 1, 'tail_drawdown_max': 1, 'best_last_gap_max': 1})
    root = tmp_path / 'confirmation'; root.mkdir()
    configs = suite.configs_for(config(tmp_path / 'unused'), root, 'cpu')
    selection = {'selected': 'validation_or_limit_then_stabilize_v1', 'gate': suite.GATE,
                 'quality_policy': baseline.POLICY, 'source_sha256': source_fingerprint()}
    original_ensure = suite.ensure_run
    original_evaluate = baseline.evaluate_group

    def ensure(cfg):
        assert json.loads((root / 'selection.json').read_text()) == selection
        return original_ensure(cfg)

    def evaluate(r, cfg, episodes):
        assert len(list(root.glob('*/seed*/results.json'))) == 15
        return original_evaluate(r, cfg, episodes)

    monkeypatch.setattr(suite, 'ensure_run', ensure)
    monkeypatch.setattr(baseline, 'evaluate_group', evaluate)
    result = suite.execute(root, configs, selection, episodes=2)
    assert result['status'] == ('random_baseline_ready' if pass_quality else 'needs_review')
    assert result['completed_runs'] == result['expected_runs'] == 15
    assert result['completed_evaluation_groups'] == 3
    assert len(list(root.glob('*/seed*/best_evaluation.json'))) == 15
    for name, (graph, split) in suite.CONFIRMATIONS.items():
        assert len(result['groups'][name]['rows']) == 5
        for seed in suite.SEEDS:
            ck = load_checkpoint(root / name / f'seed{seed}/last.pt')
            assert 'lineage' not in ck and ck['cfg']['seed'] == seed
            assert ck['cfg']['task']['split_seed'] == split and ck['cfg']['model']['graph']['seed'] == graph
            assert ck['step'] == 12 and ck['validation_gate']['trigger_reason'] == 'budget_limit'
    files = list(root.glob('*/seed*/*.pt')) + list(root.glob('*/seed*/best_evaluation.json'))
    before = {p: p.stat().st_mtime_ns for p in files}
    assert suite.execute(root, configs, selection, episodes=2) == result
    assert before == {p: p.stat().st_mtime_ns for p in before}
    with pytest.raises(ValueError, match='Zamknięty'):
        suite.execute(root, configs, selection | {'selected': 'changed'}, episodes=2)


def test_dry_run_does_not_start_training_and_root_is_protected(tmp_path, monkeypatch):
    source = tmp_path / 'source'; source.mkdir()
    root = tmp_path / 'confirmation'
    monkeypatch.setattr(suite, 'evidence', lambda p: (config(tmp_path),
        {'directory': str(p), 'parent_series': str(tmp_path / 'parents')}))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(sys, 'argv', ['final_confirmation', '--source', str(source), '--root', str(root), '--dry-run'])
    suite.main()
    assert not root.exists()
    monkeypatch.setattr(sys, 'argv', ['final_confirmation', '--source', str(source), '--root', str(source), '--dry-run'])
    with pytest.raises(SystemExit):
        suite.main()
