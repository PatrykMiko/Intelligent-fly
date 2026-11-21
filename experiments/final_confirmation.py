"""15 potwierdzeń od zera: redukcja po jakości lub najpóźniej po 30k, potem 5k stabilizacji.

python -m experiments.final_confirmation --device cuda
Wznawianie tą samą komendą; bez nowych pilotaży, strojenia na testach i importu connectome.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from experiments import postgate_control as control
from experiments import random_baseline as baseline
from experiments.adaptive_lr import CONFIRMATIONS, GATE as ORIGINAL_GATE, assess_run, summarize
from experiments.preconnectome import SEEDS, configuration, ensure_run
from train.branching import branch_config, file_hash
from train.train import load_config, source_fingerprint

GATE = ORIGINAL_GATE | {'reduce_at_limit': True}


def evidence(source):
    """Tylko odczyt zamkniętej kontroli: hashe i zgodność ośmiu gałęzi."""
    m = baseline.read_json(source / 'suite.json')
    result = baseline.read_json(source / 'comparison.json')
    if (result['status'] != 'diagnostic_complete' or result['completed_runs'] != 8 or result['expected_runs'] != 8
            or m['extra_steps'] != 5000 or m['parent_steps'] != 30000 or m['variants'] != control.VARIANTS
            or m['eval_splits'] != ['train', 'val'] or len(result['rows']) != 4):
        raise ValueError('Wymagana ukończona kontrola ośmiu kontynuacji po 30k')
    if control.parent_set(Path(m['source'])) != m['parents']:
        raise ValueError('Zmienili się rodzice kontroli')
    for name, expected in m['source_files'].items():
        if file_hash(Path(m['source']) / name) != expected:
            raise ValueError('Zmienione źródła zamkniętej kontroli')
    hashes = {name: file_hash(source / name) for name in ('suite.json', 'comparison.json')}
    for pair, row in zip(m['parents'], result['rows']):
        if row['case'] != pair['case'] or set(row['variants']) != set(control.VARIANTS):
            raise ValueError('Niezgodne przypadki kontroli')
        for variant, scale in control.VARIANTS.items():
            cfg, _ = branch_config(pair['parent']['directory'], source, f"{variant}_{pair['suffix']}",
                                   5000, scale, m['device'], allow_untriggered_gate=True)
            d = source / cfg['name'] / f"seed{pair['seed']}"
            measured = control.validate_child(d, cfg, pair['parent'], expected_source=m['source_sha256'])
            if measured != row['variants'][variant]['learning'] or measured['recorded_failure']:
                raise ValueError('Zmienione wyniki gałęzi kontroli')
            for filename in ('config.yaml', 'results.json', 'parent.json', 'metrics.csv', 'telemetry.csv',
                             'best.pt', 'last.pt', 'initial.pt', 'graph.npz', 'environment.json'):
                path = d / filename
                hashes[str(path.relative_to(source))] = file_hash(path)
    base = load_config(Path(m['parents'][0]['parent']['directory']) / 'config.yaml')
    base['train']['num_threads'] = m['parents'][0]['parent']['threads']
    return base, {'directory': str(source), 'files': hashes, 'parent_series': m['source'],
                  'source_sha256': m['source_sha256'], 'scope': 'development_evidence_not_confirmation'}


def configs_for(base, root, device):
    configs = {}
    for name, (graph, split) in CONFIRMATIONS.items():
        cfg = copy.deepcopy(base)
        cfg.update(name=name, seed=0, out_dir=str(root), device=device)
        cfg['model']['graph']['seed'] = graph
        cfg['task']['split_seed'] = split
        cfg['train'].update(lr=0.003, lr_schedule='validation_gate', validation_gate=copy.deepcopy(GATE),
                            steps=GATE['max_high_steps'] + GATE['stabilization_steps'], evaluate_tests=False)
        configs[name] = cfg
    return configs


def write_report(root, groups, evaluations, *, final=False):
    completed = sum(len(g['rows']) for g in groups.values())
    total = len(CONFIRMATIONS) * len(SEEDS)
    checks = {f'validation/{name}': name in groups and len(groups[name]['rows']) == len(SEEDS)
              and groups[name]['passed'] for name in CONFIRMATIONS}
    for name, e in evaluations.items():
        for split in baseline.SPLITS:
            checks[f'test/{name}/{split}'] = baseline.quality(e['tests'][split])
    complete = completed == total and set(evaluations) == set(CONFIRMATIONS)
    if final and not complete:
        raise ValueError('Nie można zamknąć raportu bez wszystkich treningów i testów')
    status = ('random_baseline_ready' if all(checks.values()) else 'needs_review') if final else (
        'evaluating' if completed == total else 'training')
    result = {'status': status, 'completed_runs': completed, 'expected_runs': total,
              'completed_evaluation_groups': len(evaluations), 'expected_evaluation_groups': len(CONFIRMATIONS),
              'gate': GATE, 'quality_policy': baseline.POLICY, 'groups': groups,
              'evaluations': evaluations, 'checks': checks, 'connectome_ready': status == 'random_baseline_ready',
              'scope': 'random_graph_binary_teacher_reset; next step is full_connectome_feasibility_test'}
    baseline.save_json(root / 'readiness.json', result)
    lines = ['# Końcowe potwierdzenie procedury na grafie losowym', '',
             f'Status: **{status}**; treningi {completed}/{total}; oceny grup {len(evaluations)}/{len(CONFIRMATIONS)}.', '',
             'Wszystkie treningi od zera. Jedna ustalona procedura; bez ponownego doboru ustawień.',
             'Redukcja LR: utrzymana dobra walidacja albo limit fazy uczenia; następnie pełna faza stabilizacji.', '',
             '| Grupa | Seed | Powód redukcji | Krok redukcji | Koniec | Val best | Val last | Spadek stabilizacji [pp] | Warunki |',
             '|---|---|---|---|---|---|---|---|---|']
    for name, g in groups.items():
        for row in g['rows']:
            failed = ', '.join(k for k, ok in row['checks'].items() if not ok) or 'OK'
            drop = '—' if row['stabilization_drawdown'] is None else f"{100*row['stabilization_drawdown']:.2f}"
            lines.append(f"| {name} | {row['seed']} | {row['trigger_reason']} | {row['trigger_step']} | {row['steps']} | "
                         f"{row['best']:.3f} | {row['last']:.3f} | {drop} | {failed} |")
    lines += ['', '| Grupa | Val best średnia ± SD | Minimum best | Val last średnia ± SD | Warunki grupy |',
              '|---|---|---|---|---|']
    for name, g in groups.items():
        b, l = g['validation'], g['final_validation']
        state = 'niepełna' if len(g['rows']) < len(SEEDS) else ('OK' if g['passed'] else 'needs_review')
        lines.append(f"| {name} | {b['mean']:.3f} ± {b['sd']:.3f} | {b['min']:.3f} | "
                     f"{l['mean']:.3f} ± {l['sd']:.3f} | {state} |")
    if evaluations:
        lines += ['', '| Grupa | Test par | Test X | Test stanów | Cały rollout |', '|---|---|---|---|---|']
        for name, e in evaluations.items():
            vals = [f"{e['tests'][s]['mean']:.3f} ± {e['tests'][s]['sd']:.3f}" for s in baseline.SPLITS]
            lines.append(f"| {name} | " + ' | '.join(vals) + f" | {e['rollout']['episode_exact']['mean']:.3f} |")
    lines += ['', 'validation = próg jakości; budget_limit = wymuszona redukcja przy limicie, nie zaliczenie progu 95%.',
              'Oba powody są dopuszczone w tym nowym protokole. Wynik wcześniejszego pilotażu needs_review pozostaje niezmieniony.',
              'Jakość grup: średnia ≥75%, minimum ≥50%, SD ≤15 pp dla best i last walidacji oraz każdego testu best.',
              'Stabilność każdego biegu: spadek od punktu redukcji ≤20 pp i best–last całego biegu ≤10 pp; pełna faza stabilizacji.',
              'Wszystkie ziarna pozostają w raporcie. Nieudany warunek nie uruchamia nowego wariantu ani przedłużenia.',
              'Testy: dopiero po ukończeniu 15 treningów, checkpoint best wybrany po walidacji. Pełna enumeracja i rollout raportowane osobno.',
              'To ocena jednej wybranej procedury. Nie dowodzi jej przewagi nad stałym LR przy równym budżecie.',
              'Graf/podział 0/0 to powtórzenie na ustawieniu rozwojowym; 2/0 sprawdza nowy graf, 0/3 nowy podział.',
              'random_baseline_ready pozwala rozpocząć import i test wykonalności pełnego connectome, następnie krótki pilotaż.',
              'Fragment nie jest obowiązkowy. Gotowość nie oznacza gwarancji dopasowania pełnego grafu do GPU ani niezawodnego rollout.']
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f"Raport: {root / 'report.md'} — {status}, {completed}/{total}", flush=True)
    return result


def execute(root, configs, selection, episodes=2048):
    # Zamknij procedurę PRZED treningiem potwierdzeń i dostępem do testów.
    baseline.save_json(root / 'selection.json', selection, frozen=True)
    groups, evaluations = {}, {}
    write_report(root, groups, evaluations)
    for name, cfg in configs.items():
        rows = []
        for seed in SEEDS:
            seeded = configuration(cfg, name, seed)
            ensure_run(seeded)
            row = assess_run(root / name / f'seed{seed}', seeded)
            if row['start_step'] != 0:
                raise ValueError('Potwierdzenie musi zaczynać od zera')
            rows.append(row)
            groups[name] = summarize(rows)
            write_report(root, groups, evaluations)
    # Wyniki walidacji nie dobierają procedury ani nie odrzucają grup przed testem.
    for name, cfg in configs.items():
        evaluations[name] = baseline.evaluate_group(root, cfg, episodes)
        write_report(root, groups, evaluations)
    return write_report(root, groups, evaluations, final=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path('runs/postgate_control'))
    ap.add_argument('--root', type=Path, default=Path('runs/final_confirmation'))
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    if not a.dry_run and a.device == 'cuda' and not torch.cuda.is_available():
        ap.error('PyTorch nie widzi CUDA; uruchom na laptopie z GPU lub jawnie podaj --device cpu')
    source, root = a.source.resolve(), a.root.resolve()
    if source == root or source in root.parents or root in source.parents:
        ap.error('Katalog wyników musi być oddzielny od źródeł')
    base, provenance = evidence(source)
    parent_series = Path(provenance['parent_series']).resolve()
    if root == parent_series or root in parent_series.parents or parent_series in root.parents:
        ap.error('Katalog wyników musi być oddzielny od rodziców kontroli')
    configs = configs_for(base, root, a.device)
    selection = {'selected': 'validation_or_limit_then_stabilize_v1', 'gate': GATE,
                 'quality_policy': baseline.POLICY, 'evidence': provenance,
                 'criterion': 'development_validation_and_stability; frozen_before_confirmation',
                 'source_sha256': source_fingerprint()}
    manifest = {'version': 1, 'configs': configs, 'seeds': list(SEEDS), 'test_episodes': 2048,
                'selection': selection, 'source_sha256': source_fingerprint()}
    if a.dry_run:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        print('15 treningów od zera, od około 25,2k do 35k kroków każdy; potem testy. Bez nowych pilotaży.')
        return
    if root.exists() and any(root.iterdir()) and not (root / 'suite.json').exists():
        ap.error('Niepusty katalog bez manifestu; wybierz nowy --root')
    root.mkdir(parents=True, exist_ok=True)
    baseline.save_json(root / 'suite.json', manifest, frozen=True)
    execute(root, configs, selection)


if __name__ == '__main__':
    main()
