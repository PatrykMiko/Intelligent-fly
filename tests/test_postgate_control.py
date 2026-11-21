"""Jawne odgałęzienie po nieosiągnięciu progu, osiem biegów, wznowienie i ochrona źródeł."""
import copy
import json
import sys

import pytest

torch = pytest.importorskip('torch')
from experiments import postgate_control as suite
from experiments.adaptive_lr import assess_run, summarize
from train.branching import branch_config, file_hash, inspect_parent, prepare_branch
from train.checkpoints import load_checkpoint
from train.train import run, source_fingerprint


GATE = {'threshold': 1.0, 'consecutive': 2, 'min_high_steps': 4,
        'max_high_steps': 8, 'stabilization_steps': 4, 'factor': 0.1}


def config(root, suffix, seed):
    return {'name': f'pilot_{suffix}', 'seed': seed, 'device': 'cpu', 'out_dir': str(root),
            'task': {'seq_len': 2, 'screen_encoding': 'binary', 'legs_mode': 'teacher',
                     'split_seed': 2 if suffix == 'split2' else 0},
            'model': {'name': 'rate', 'inner_steps': 4, 'reset_each_step': True,
                      'graph': {'kind': 'random_layered', 'seed': 1 if suffix == 'graph1' else 0,
                                'n_input': 4, 'n_sensor': 3, 'n_hidden': 8, 'n_hidden_layers': 1,
                                'motor_per_leg': 1, 'p_ff': 0.8}},
            'train': {'steps': 12, 'batch_size': 2, 'eval_every': 2, 'log_every': 1,
                      'eval_episodes': 2, 'eval_chunk': 8, 'microbatch_size': 4, 'diagnostic_batch_size': 1,
                      'lr': 0.003, 'lr_schedule': 'validation_gate', 'validation_gate': copy.deepcopy(GATE),
                      'weight_decay': 0.05, 'num_threads': 1, 'eval_protocol': 'independent_v2', 'evaluate_tests': False}}


def fixture_source(root, monkeypatch):
    monkeypatch.setattr(suite, 'PARENT_STEPS', 8)
    monkeypatch.setattr(suite, 'EXTRA_STEPS', 4)
    rows = []
    for suffix, seed in suite.CASES:
        cfg = config(root, suffix, seed)
        run(cfg)
        row = assess_run(root / cfg['name'] / f'seed{seed}', cfg)
        row['case'] = f'{suffix}_seed{seed}'
        rows.append(row)
    pilot = summarize(rows)
    for filename, data in {
        'suite.json': {'gate': GATE, 'source_sha256': source_fingerprint()},
        'selection.json': {'selected': None, 'pilot': pilot, 'gate': GATE, 'source_sha256': source_fingerprint()},
        'readiness.json': {'status': 'needs_review', 'pilot': pilot, 'gate': GATE}
    }.items():
        (root / filename).write_text(json.dumps(data))
    return suite.parent_set(root)


def same_state(a, b):
    for k in a['model']:
        torch.testing.assert_close(a['model'][k], b['model'][k], atol=0, rtol=0)
    assert a['numpy_rng'] == b['numpy_rng']
    torch.testing.assert_close(a['torch_rng'], b['torch_rng'], atol=0, rtol=0)
    for k, state in a['optimizer']['state'].items():
        for name, value in state.items():
            torch.testing.assert_close(value, b['optimizer']['state'][k][name], atol=0, rtol=0)


def test_eight_paired_branches_resume_preserve_sources_and_cache(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    parents = fixture_source(source, monkeypatch)
    before = {p: file_hash(p) for p in source.rglob('*') if p.is_file()}
    root = tmp_path / 'control'; root.mkdir()
    pair = parents[0]
    parent = pair['parent']['directory']
    cfg, _ = branch_config(parent, root, 'low_graph1', 4, 0.1, 'cpu', allow_untriggered_gate=True)
    partial = prepare_branch(parent, cfg, allow_untriggered_gate=True)
    run(cfg, resume=True, stop_after=10)
    result = suite.execute(root, parents, 'cpu')
    assert result['status'] == 'diagnostic_complete' and result['completed_runs'] == 8
    assert not result['connectome_ready']
    assert len(list(root.glob('*/seed*/results.json'))) == 8
    assert not list(root.rglob('best_evaluation.json'))
    assert len(list((root / 'diagnostics').glob('*.json'))) == 12  # 4 rodziców + 8 gałęzi
    for row in result['rows']:
        assert set(row['variants']) == {'low', 'high'}
        for variant in row['variants'].values():
            for ck in variant['diagnostics']['checkpoints'].values():
                assert set(ck['splits']) == {'train', 'val'}
    for p in parents:
        original = load_checkpoint(p['parent']['directory'] + '/last.pt')
        initials = []
        for variant, scale in suite.VARIANTS.items():
            d = root / f"{variant}_{p['suffix']}" / f"seed{p['seed']}"
            ck = load_checkpoint(d / 'initial.pt'); initials.append(ck)
            same_state(original, ck)
            assert ck['step'] == 8 and ck['best_step'] == 8
            assert ck['cfg']['train']['lr_schedule'] == 'constant'
            assert 'validation_gate' not in ck and 'validation_gate' not in ck['cfg']['train']
            assert ck['optimizer']['param_groups'][0]['lr'] == pytest.approx(0.003 * scale)
            assert load_checkpoint(d / 'last.pt')['step'] == 12
        same_state(*initials)
    full_cfg, _ = branch_config(parent, tmp_path / 'uninterrupted', 'full', 4, 0.1, 'cpu', allow_untriggered_gate=True)
    full = prepare_branch(parent, full_cfg, allow_untriggered_gate=True)
    run(full_cfg, resume=True)
    same_state(load_checkpoint(full / 'last.pt'), load_checkpoint(partial / 'last.pt'))
    times = {p: p.stat().st_mtime_ns for p in root.rglob('*') if p.suffix in ('.pt', '.json')}
    assert suite.execute(root, parents, 'cpu') == result
    # comparison.json is an updated aggregate; cached metrics/checkpoints must not be rewritten.
    assert all(p.stat().st_mtime_ns == t for p, t in times.items() if p.name != 'comparison.json')
    assert before == {p: file_hash(p) for p in before}


def test_gate_parent_requires_explicit_fork_and_rejects_triggered_or_incomplete(tmp_path):
    cfg = config(tmp_path, 'graph1', 1)
    directory = tmp_path / cfg['name'] / 'seed1'
    run(cfg, stop_after=6)
    with pytest.raises((ValueError, FileNotFoundError)):
        inspect_parent(directory, allow_untriggered_gate=True)
    run(cfg, resume=True)
    with pytest.raises(ValueError):
        inspect_parent(directory)
    inspect_parent(directory, allow_untriggered_gate=True)
    cfg = config(tmp_path / 'passed', 'graph1', 1)
    cfg['train']['validation_gate']['threshold'] = 0
    run(cfg)
    with pytest.raises(ValueError):
        inspect_parent(tmp_path / 'passed/pilot_graph1/seed1', allow_untriggered_gate=True)


def test_changed_parent_fails_before_any_branch_and_dry_run_does_not_write(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    parents = fixture_source(source, monkeypatch)
    root = tmp_path / 'control'
    monkeypatch.setattr(sys, 'argv', ['postgate_control', '--source', str(source), '--root', str(root), '--dry-run'])
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    suite.main()
    assert not root.exists()
    # Nawet zmiana ostatniego rodzica blokuje serię przed uruchomieniem pierwszego treningu.
    p = source / 'pilot_split2/seed3/environment.json'
    p.write_text(p.read_text() + '\n')
    with pytest.raises(ValueError, match='Rodzic zmienił'):
        suite.execute(root, parents, 'cpu')
    assert not root.exists()
    monkeypatch.setattr(sys, 'argv', ['postgate_control', '--source', str(source), '--root', str(source), '--dry-run'])
    with pytest.raises(SystemExit):
        suite.main()
