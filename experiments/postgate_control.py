"""Osiem kontynuacji po 30k: sparowane LR 0,0003 i 0,003, tylko train/val.

python -m experiments.postgate_control --device cuda
Ta sama komenda wznawia serię. Nie uruchamia potwierdzeń ani connectome.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from experiments.adaptive_lr import assess_run
from experiments.preconnectome import ensure_run
from experiments.random_baseline import read_json, save_json
from experiments.weak_seed_control import learning_summary
from scripts.bit5_diagnostics import analyze, report as bit_report
from train.branching import branch_config, file_hash, inspect_parent, prepare_branch
from train.checkpoints import load_checkpoint, model_from_checkpoint
from train.train import load_config, source_fingerprint

CASES = (('graph1', 1), ('graph1', 2), ('split2', 2), ('split2', 3))
PARENT_STEPS = 30000
EXTRA_STEPS = 5000
VARIANTS = {'low': 0.1, 'high': 1.0}


def parent_set(source):
    manifest = read_json(source / 'suite.json')
    readiness = read_json(source / 'readiness.json')
    selection = read_json(source / 'selection.json')
    if (readiness['status'] != 'needs_review' or selection['selected'] is not None
            or selection['pilot'] != readiness['pilot'] or selection['gate'] != manifest['gate']
            or readiness['gate'] != manifest['gate'] or selection['source_sha256'] != manifest['source_sha256']):
        raise ValueError('Oczekiwana zakończona, niezaliczona seria adaptacyjna')
    parents = []
    for suffix, seed in CASES:
        case = f'{suffix}_seed{seed}'
        directory = source / f'pilot_{suffix}' / f'seed{seed}'
        ck, info = inspect_parent(directory, allow_untriggered_gate=True)
        cfg = ck['cfg']
        if (info['step'] != PARENT_STEPS or info['seed'] != seed
                or cfg['train']['lr_schedule'] != 'validation_gate' or cfg['train']['lr'] != 0.003
                or cfg['train']['validation_gate'] != manifest['gate']
                or cfg['model']['graph']['seed'] != (1 if suffix == 'graph1' else 0)
                or cfg['task']['split_seed'] != (2 if suffix == 'split2' else 0)):
            raise ValueError(f'Niezgodny rodzic: {directory}')
        row = assess_run(directory, cfg, expected_source=manifest['source_sha256'])
        row['case'] = case
        matching = [v for v in readiness['pilot']['rows'] if v['case'] == case]
        if matching != [row] or row['trigger_step'] is not None:
            raise ValueError(f'Niezgodny raport rodzica: {directory}')
        parents.append({'case': case, 'suffix': suffix, 'seed': seed, 'parent': info})
    return parents


def validate_child(directory, cfg, parent, *, expected_source=None):
    code_hash = expected_source or source_fingerprint()
    summary = learning_summary(directory, parent['step'])
    result = read_json(directory / 'results.json')
    lineage = read_json(directory / 'parent.json')
    environment = read_json(directory / 'environment.json')
    if (load_config(directory / 'config.yaml') != cfg or result['lineage'] != lineage
            or lineage['parent'] != parent or lineage['config'] != cfg
            or lineage['kind'] != 'untriggered_gate_to_constant_v1'
            or result['source_sha256'] != code_hash
            or environment['source_sha256'] != code_hash
            or lineage['source_sha256'] != code_hash or 'validation_gate' in result):
        raise ValueError(f'Niezgodna nowa gałąź: {directory}')
    for filename, step in [('last.pt', cfg['train']['steps']), ('best.pt', result['best_step'])]:
        ck = load_checkpoint(directory / filename)
        if (ck['cfg'] != cfg or ck['step'] != step or ck['lineage'] != lineage
                or ck['source_sha256'] != code_hash or 'validation_gate' in ck or ck['scheduler'] is not None):
            raise ValueError(f'Niezgodny checkpoint: {directory / filename}')
        model_from_checkpoint(ck, directory / filename)
    # LR każdej grupy ma pozostać stały, także w checkpointach wznowienia.
    initial = load_checkpoint(directory / 'initial.pt')
    last = load_checkpoint(directory / 'last.pt')
    expected_lr = {g['group_name']: g['lr'] for g in initial['optimizer']['param_groups']}
    if {g['group_name']: g['lr'] for g in last['optimizer']['param_groups']} != expected_lr:
        raise ValueError('LR zmienił się podczas stałej kontynuacji')
    import csv
    with (directory / 'telemetry.csv').open() as f:
        for row in csv.DictReader(f):
            for name, lr in expected_lr.items():
                if not math.isclose(float(row[f'lr/{name}']), lr, rel_tol=1e-9):
                    raise ValueError('Telemetria zawiera inny LR')
    return summary


def write_report(root, rows):
    count = sum(len(row['variants']) for row in rows)
    expected = len(CASES) * len(VARIANTS)
    status = 'diagnostic_complete' if count == expected else 'in_progress'
    result = {'status': status, 'completed_runs': count, 'expected_runs': expected, 'rows': rows,
              'connectome_ready': False, 'scope': 'selected_untriggered_seeds_training_and_validation_only'}
    save_json(root / 'comparison.json', result)
    lines = ['# Kontrola końcowego dostrojenia po 30k', '', f'Status: **{status}**, {count}/{expected} treningów.', '',
             'Obie gałęzie zaczynają od tego samego last.pt po 30k, z zachowaniem optymalizatora i RNG.',
             'Stałe LR 0,0003 i 0,003; po 5000 dodatkowych kroków. Bez warunku 95% w nowej fazie.', '',
             '| Przypadek | LR | Val start | Val best | Val last | Największy spadek [pp] | Best–last [pp] |',
             '|---|---|---|---|---|---|---|']
    for row in rows:
        for variant, v in row['variants'].items():
            s = v['learning']
            lines.append(f"| {row['case']} | {v['lr']} | {s['initial']:.3f} | {s['best']:.3f} | {s['last']:.3f} | "
                         f"{100*s['drawdown']:.2f} | {100*s['best_last_gap']:.2f} |")
    lines += ['', '| Przypadek | Low–high val best [pp] | Low–high val last [pp] |', '|---|---|---|']
    for row in rows:
        if set(row['variants']) == set(VARIANTS):
            low, high = [row['variants'][k]['learning'] for k in ('low', 'high')]
            lines.append(f"| {row['case']} | {100*(low['best']-high['best']):+.2f} | {100*(low['last']-high['last']):+.2f} |")
    lines += ['', '## Pełna enumeracja końcowych checkpointów', '',
              '| Przypadek | Wariant | Train exact | Val exact | Luka train–val [pp] | Bit 5 train | Bit 5 val |',
              '|---|---|---|---|---|---|---|']
    for row in rows:
        measurements = {'parent': row['parent_diagnostics']} | {k: v['diagnostics'] for k, v in row['variants'].items()}
        for variant, d in measurements.items():
            t, v = [d['checkpoints']['last.pt']['splits'][s] for s in ('train', 'val')]
            lines.append(f"| {row['case']} | {variant} | {t['exact']:.3f} | {v['exact']:.3f} | "
                         f"{100*(t['exact']-v['exact']):.2f} | {t['bit_accuracy'][5]:.3f} | {v['bit_accuracy'][5]:.3f} |")
    lines += ['', '## Interpretacja', '',
              'Poprawa przy niskim LR względem rodzica i kontroli uzasadni sprawdzenie reguły redukcji najpóźniej przy limicie.',
              'Sama stabilność bez poprawy walidacji nie rozwiązuje luki generalizacji. Brak poprawy nie uruchamia kolejnego przedłużenia.',
              'Wybrane cztery przypadki służą diagnostyce. diagnostic_complete oznacza wykonanie porównania, nie zaliczenie gotowości.',
              'Nie zmieniono wyniku needs_review poprzedniej serii. Nie wykonano testów końcowych, 15 potwierdzeń ani treningów connectome.',
              'Best obejmuje punkt rodzicielski last.pt i nową fazę; nie dziedziczy wcześniejszego best rodzica.',
              'Enumeracja waży trójki równomiernie i może różnić się od walidacji epizodowej. Szczegóły: comparison.json i diagnostics/report.md.',
              'Na CUDA niewymuszone algorytmy deterministyczne mogą powodować różnice mimo zachowania stanu startowego.']
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f"Raport: {root / 'report.md'} — {status} ({count}/{expected})", flush=True)
    return result


def execute(root, parents, device):
    # Sprawdź wszystkich rodziców przed rozpoczęciem kosztownej pracy.
    for pair in parents:
        _, info = inspect_parent(pair['parent']['directory'], allow_untriggered_gate=True)
        if info != pair['parent']:
            raise ValueError('Rodzic zmienił się od zamknięcia protokołu')
    rows, details = [], {}
    for pair in parents:
        parent = Path(pair['parent']['directory'])
        torch.set_num_threads(pair['parent']['threads'])
        initial_d = analyze(parent, root / 'diagnostics' / f"{pair['case']}_parent.json", device)
        details[f"{pair['case']}_parent"] = initial_d
        row = {'case': pair['case'], 'parent_diagnostics': initial_d, 'variants': {}}
        rows.append(row)
        for variant, scale in VARIANTS.items():
            cfg, _ = branch_config(parent, root, f"{variant}_{pair['suffix']}", EXTRA_STEPS, scale, device,
                                   allow_untriggered_gate=True)
            directory = prepare_branch(parent, cfg, expected_parent=pair['parent'], allow_untriggered_gate=True)
            ensure_run(cfg)
            metrics = validate_child(directory, cfg, pair['parent'])
            diagnostic = analyze(directory, root / 'diagnostics' / f"{pair['case']}_{variant}.json", device)
            details[f"{pair['case']}_{variant}"] = diagnostic
            row['variants'][variant] = {'lr': cfg['train']['lr'], 'learning': metrics, 'diagnostics': diagnostic}
            bit_report(root / 'diagnostics', details)
            write_report(root, rows)
    return read_json(root / 'comparison.json')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path('runs/adaptive_lr'))
    ap.add_argument('--root', type=Path, default=Path('runs/postgate_control'))
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    if not a.dry_run and a.device == 'cuda' and not torch.cuda.is_available():
        ap.error('PyTorch nie widzi CUDA; użyj laptopa z GPU albo jawnie --device cpu')
    source, root = a.source.resolve(), a.root.resolve()
    if source == root or source in root.parents or root in source.parents:
        ap.error('Wyniki muszą mieć katalog oddzielny od serii źródłowej')
    parents = parent_set(source)
    manifest = {'version': 1, 'source': str(source), 'root': str(root), 'device': a.device,
                'parents': parents, 'source_files': {f: file_hash(source / f)
                    for f in ('suite.json', 'selection.json', 'readiness.json')},
                'extra_steps': EXTRA_STEPS, 'variants': VARIANTS, 'parent_steps': PARENT_STEPS,
                'source_sha256': source_fingerprint(), 'eval_splits': ['train', 'val']}
    if a.dry_run:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        print('4 rodziców po 30k; 8 kontynuacji po 5k = 40k nowych aktualizacji. Bez testów końcowych i potwierdzeń.')
        return
    if root.exists() and any(root.iterdir()) and not (root / 'suite.json').exists():
        ap.error('Niepusty katalog bez manifestu; wybierz nowy --root')
    root.mkdir(parents=True, exist_ok=True)
    save_json(root / 'suite.json', manifest, frozen=True)
    execute(root, parents, a.device)


if __name__ == '__main__':
    main()
