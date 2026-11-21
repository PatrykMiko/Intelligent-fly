"""Pilotaż validation_gate, diagnostyka bitu 5 i warunkowe potwierdzenie na 15 treningach.

python -m experiments.adaptive_lr --device cuda --stage all
Ta sama komenda wznawia serię. Nie importuje connectome.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
from pathlib import Path

import torch

from experiments import random_baseline as baseline
from experiments.preconnectome import SEEDS, configuration, ensure_run
from experiments.weak_seed_control import CASES, inspect_pair
from scripts.bit5_diagnostics import analyze, historical_runs, report as bit_report
from train.branching import branch_config, file_hash, inspect_parent, prepare_branch
from train.checkpoints import load_checkpoint, model_from_checkpoint
from train.train import build_optimizer, load_config, source_fingerprint
from train.validation_gate import ValidationGate

GATE = {'threshold': 0.95, 'consecutive': 3, 'min_high_steps': 20000,
        'max_high_steps': 30000, 'stabilization_steps': 5000, 'factor': 0.1}
CONFIRMATIONS = {'confirm_base': (0, 0), 'confirm_graph2': (2, 0), 'confirm_split3': (0, 3)}


def assess_run(directory, cfg, *, expected_source=None):
    """Odtwarza decyzję harmonogramu z CSV i sprawdza rzeczywisty budżet/stabilizację."""
    r = baseline.read_json(directory / 'results.json')
    if (load_config(directory / 'config.yaml') != cfg or r['source_sha256'] != (expected_source or source_fingerprint())
            or r['status'] != 'complete' or r['seed'] != cfg['seed']):
        raise ValueError(f'Niezgodny wynik {directory}')
    start = r.get('lineage', {}).get('start_step', 0)
    end = r['steps']
    with (directory / 'metrics.csv').open() as f:
        rows = [v for v in csv.DictReader(f) if v['split'] == 'val']
    expected = list(range(start + cfg['train']['eval_every'], end + 1, cfg['train']['eval_every']))
    if start:
        expected.insert(0, start)
    if [int(v['step']) for v in rows] != expected or not rows:
        raise ValueError(f'Niepełna siatka walidacji: {directory}')
    gate = ValidationGate(cfg['train'])
    values = []
    trigger = None
    for v in rows:
        step, exact = int(v['step']), float(v['exact'])
        if step > gate.state['end_step']:
            raise ValueError('Trening przekroczył wyznaczony koniec')
        if gate.observe(step, exact):
            trigger = step
        values.append(exact)
    if gate.result(end) != r['validation_gate'] or end != gate.state['end_step']:
        raise ValueError(f'Błędny stan lub budżet harmonogramu: {directory}')
    if (abs(max(values) - r['best']['val']['exact']) > 1e-9
            or abs(values[-1] - r['final']['val']['exact']) > 1e-9):
        raise ValueError('CSV nie zgadza się z results.json')
    with (directory / 'telemetry.csv').open() as f:
        telemetry = list(csv.DictReader(f))
    if ([int(v['step']) for v in telemetry] != expected or
            not all(math.isfinite(float(v)) for row in telemetry for v in row.values() if v)):
        raise ValueError('Niepełna lub niefinitywna telemetria')
    lr_keys = [k for k in telemetry[0] if k.startswith('lr/')]
    last_ck = load_checkpoint(directory / 'last.pt')
    model = model_from_checkpoint(last_ck, directory / 'last.pt')
    initial_rates = {f"lr/{g['group_name']}": g['lr'] for g in build_optimizer(model, cfg['train']).param_groups}
    if set(lr_keys) != set(initial_rates):
        raise ValueError('Niezgodne grupy telemetrii LR')
    for row in telemetry:
        factor = cfg['train']['validation_gate']['factor'] if trigger is not None and int(row['step']) > trigger else 1
        for k in lr_keys:
            if not math.isclose(float(row[k]), initial_rates[k] * factor, rel_tol=1e-9):
                raise ValueError('Telemetria LR nie odpowiada harmonogramowi')
    for g in last_ck['optimizer']['param_groups']:
        expected_lr = initial_rates[f"lr/{g['group_name']}"] * (gate.policy['factor'] if trigger is not None else 1)
        if not math.isclose(g['lr'], expected_lr, rel_tol=1e-9):
            raise ValueError('Checkpoint optymalizatora ma inny LR')
    for name, step in [('last.pt', end), ('best.pt', r['best_step'])]:
        ck = load_checkpoint(directory / name)
        if (ck['cfg'] != cfg or ck['step'] != step or ck['source_sha256'] != r['source_sha256']
                or ck.get('lineage') != r.get('lineage')):
            raise ValueError('Niezgodny checkpoint')
        model_from_checkpoint(ck, directory / name)
        if name == 'last.pt' and ck['validation_gate'] != gate.state:
            raise ValueError('Checkpoint zawiera inny harmonogram')
    graph = baseline.read_json(directory / 'graph_report.json')
    tail = [float(v['exact']) for v in rows if trigger is not None and int(v['step']) >= trigger]
    reduction_check = 'reduction_executed' if gate.policy.get('reduce_at_limit') else 'threshold_reached'
    checks = {reduction_check: trigger is not None,
              'stabilization_complete': gate.result(end)['stabilization_complete'],
              'minimum_budget': end >= baseline.POLICY['minimum_steps'],
              'stable_low_lr': bool(tail) and baseline.drawdown(tail) <= baseline.POLICY['tail_drawdown_max'],
              'best_last_close': max(values) - values[-1] <= baseline.POLICY['best_last_gap_max'],
              'no_recorded_failure': not (directory / 'failure.json').exists(),
              'reachable_outputs': graph['all_legs_receive_both_inputs'] and graph['sha256'] == r['graph_sha256']}
    summary = {'seed': cfg['seed'], 'steps': end, 'start_step': start, 'trigger_step': trigger,
            'best': max(values), 'last': values[-1], 'best_step': r['best_step'],
            'full_drawdown': baseline.drawdown(values),
            'stabilization_drawdown': baseline.drawdown(tail) if tail else None,
            'checks': checks, 'passed': all(checks.values()), 'seconds': r['seconds']}
    if gate.policy.get('reduce_at_limit'):
        summary.update(trigger_reason=gate.state['trigger_reason'], threshold_reached=gate.result(end)['threshold_reached'])
    return summary


def summarize(rows):
    best = baseline.describe([r['best'] for r in rows])
    final = baseline.describe([r['last'] for r in rows])
    return {'rows': rows, 'validation': best, 'final_validation': final,
            'passed': all(r['passed'] for r in rows) and baseline.quality(best) and baseline.quality(final)}


def write_report(root, status, pilot, confirmations=None, evaluations=None):
    confirmations, evaluations = confirmations or {}, evaluations or {}
    result = {'status': status, 'pilot': pilot, 'confirmations': confirmations, 'evaluations': evaluations,
              'gate': GATE, 'quality_policy': baseline.POLICY,
              'scope': 'random_graph_binary_teacher_reset; connectome pilot only after readiness',
              'connectome_ready': status == 'random_baseline_ready'}
    baseline.save_json(root / 'readiness.json', result)
    lines = ['# Adaptacyjna redukcja LR', '', f'Status: **{status}**.', '',
             'Próg: 95% przez 3 kolejne oceny od kroku 20k; limit większego LR 30k; stabilizacja 5k.',
             'Brak osiągnięcia progu to nieudany przebieg. Żadne ziarno nie jest odrzucane.', '',
             '| Grupa | Seed | Krok redukcji | Koniec | Val best | Val last | Spadek stabilizacji | Warunki |',
             '|---|---|---|---|---|---|---|---|']
    groups = {'pilot': pilot} | confirmations
    for name, group in groups.items():
        for row in group.get('rows', []):
            failed = ', '.join(k for k, v in row['checks'].items() if not v) or 'OK'
            drop = '—' if row['stabilization_drawdown'] is None else f"{row['stabilization_drawdown']:.3f}"
            label = row.get('case', name)
            lines.append(f"| {label} | {row['seed']} | {row['trigger_step']} | {row['steps']} | "
                         f"{row['best']:.3f} | {row['last']:.3f} | {drop} | {failed} |")
    if evaluations:
        lines += ['', '| Grupa | Test par | Test X | Test stanów | Cały rollout |', '|---|---|---|---|---|']
        for name, e in evaluations.items():
            vals = [f"{e['tests'][s]['mean']:.3f} ± {e['tests'][s]['sd']:.3f}" for s in baseline.SPLITS]
            lines.append(f"| {name} | " + ' | '.join(vals) + f" | {e['rollout']['episode_exact']['mean']:.3f} |")
    lines += ['', 'Pilotaż obejmuje pięć celowo wybranych słabych ziaren i nie jest średnią skutecznością modelu.',
              'Potwierdzenia: po pięć ziaren 0–4, od zera, dla graf/podział 0/0, 2/0 i 0/3.',
              'Testy potwierdzeń są uruchamiane dopiero po zamknięciu wyboru; nie zmieniają procedury.',
              'Nie dowodzi to przewagi nad metodą o równym budżecie: kontrolę LR wykonywaliśmy wcześniej przy innym budżecie.',
              'Gotowość dotyczy małego pilotażu connectome, nie treningu całego connectome ani niezawodnego rollout.',
              'Diagnostyka bitu 5: bit5_before/report.md oraz bit5_after/report.md (po pilotażu).']
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f"Raport {root / 'report.md'}: {status}", flush=True)
    return result


def execute(root, base, pairs, device, stage, inputs, episodes=2048):
    torch.set_num_threads(base['train']['num_threads'])
    records = {n: analyze(p, root / 'bit5_before' / f'{n}.json', device) for n, p in inputs.items()}
    bit_report(root / 'bit5_before', records)
    if stage == 'diagnose':
        print(root / 'bit5_before/report.md', flush=True)
        return {'status': 'diagnostics_complete'}
    rows = []
    after = {}
    for pair in pairs:
        parent = Path(pair['parent']['directory'])
        cfg, _ = branch_config(parent, root, f"pilot_{pair['suffix']}",
                               GATE['max_high_steps'] + GATE['stabilization_steps'] - pair['parent']['step'],
                               1.0, device, validation_gate=GATE)
        directory = prepare_branch(parent, cfg, expected_parent=pair['parent'])
        ensure_run(cfg)
        row = assess_run(directory, cfg)
        row['case'] = pair['case']
        rows.append(row)
        after[pair['case']] = analyze(directory, root / 'bit5_after' / f"{pair['case']}.json", device)
        bit_report(root / 'bit5_after', after)
        write_report(root, 'pilot_in_progress', {'rows': rows})
    pilot = summarize(rows)
    selection = {'selected': 'validation_gate' if pilot['passed'] else None, 'pilot': pilot,
                 'gate': GATE, 'policy': baseline.POLICY, 'source_sha256': source_fingerprint()}
    baseline.save_json(root / 'selection.json', selection, frozen=True)
    if not pilot['passed']:
        return write_report(root, 'needs_review', pilot)
    if stage == 'pilot':
        return write_report(root, 'awaiting_confirmation', pilot)
    confirmations, configs = {}, {}
    for name, (graph_seed, split_seed) in CONFIRMATIONS.items():
        cfg = copy.deepcopy(base)
        cfg.update(name=name, out_dir=str(root), device=device)
        cfg['model']['graph']['seed'] = graph_seed
        cfg['task']['split_seed'] = split_seed
        cfg['train'].update(steps=GATE['max_high_steps'] + GATE['stabilization_steps'],
                            lr_schedule='validation_gate', validation_gate=copy.deepcopy(GATE))
        configs[name] = cfg
        group_rows = []
        for seed in SEEDS:
            seeded = configuration(cfg, name, seed)
            ensure_run(seeded)
            group_rows.append(assess_run(root / name / f'seed{seed}', seeded))
            confirmations[name] = summarize(group_rows)
            write_report(root, 'confirmation_in_progress', pilot, confirmations)
    # Potwierdzenia nie służą ponownemu wyborowi wariantu, także gdy któreś nie przejdzie.
    evaluations = {name: baseline.evaluate_group(root, cfg, episodes) for name, cfg in configs.items()}
    passed = all(c['passed'] for c in confirmations.values()) and all(
        baseline.quality(e['tests'][s]) for e in evaluations.values() for s in baseline.SPLITS)
    return write_report(root, 'random_baseline_ready' if passed else 'needs_review', pilot, confirmations, evaluations)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('runs/adaptive_lr'))
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--stage', choices=['diagnose', 'pilot', 'all'], default='all')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    if not a.dry_run and a.device == 'cuda' and not torch.cuda.is_available():
        ap.error('PyTorch nie widzi CUDA; uruchom na laptopie lub jawnie podaj --device cpu')
    source = Path('runs/late_stabilization').resolve()
    root = a.root.resolve()
    pairs = [inspect_pair(source, suffix, seed) for suffix, seed in CASES]
    inputs = historical_runs()
    protected = [source, Path('runs/weak_seed_control').resolve()]
    if any(root == p or root in p.parents or p in root.parents for p in protected):
        ap.error('Nowy katalog musi być oddzielny od poprzednich serii')
    ck, _ = inspect_parent(pairs[0]['parent']['directory'])
    base = copy.deepcopy(ck['cfg'])
    base['train']['num_threads'] = pairs[0]['parent']['threads']
    manifest = {'version': 1, 'gate': GATE, 'quality_policy': baseline.POLICY, 'pairs': pairs,
                'base': base, 'root': str(root), 'device': a.device, 'seeds': list(SEEDS),
                'confirmations': {n: list(v) for n, v in CONFIRMATIONS.items()}, 'test_episodes': 2048,
                'source_sha256': source_fingerprint(),
                'diagnostic_inputs': {n: {'directory': str(p.resolve()), 'files': {f: file_hash(p / f)
                     for f in ('best.pt', 'last.pt', 'graph.npz')}} for n, p in inputs.items()}}
    if a.dry_run:
        import json
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        print('Pilotaż: 5 kontynuacji, do 75k nowych kroków; warunkowo 15 treningów od zera, do 525k kroków.')
        return
    if root.exists() and any(root.iterdir()) and not (root / 'suite.json').exists():
        ap.error('Niepusty katalog bez manifestu; wybierz nowy --root')
    root.mkdir(parents=True, exist_ok=True)
    baseline.save_json(root / 'suite.json', manifest, frozen=True)
    execute(root, base, pairs, a.device, a.stage, inputs)


if __name__ == '__main__':
    main()
