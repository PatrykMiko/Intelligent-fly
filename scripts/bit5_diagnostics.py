"""Pełna diagnostyka train/val: błąd i BCE bitu 5 według operacji i przeniesień."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.random_baseline import read_json, save_json
from scripts.error_analysis import carry_run_length
from task import Splits, TaskConfig, carries
from task.generator import MOVE_OP, MOVE_X
from train.branching import file_hash
from train.checkpoints import load_model
from train.evaluation import exhaustive_sets
from train.train import source_fingerprint


def summarize(logits, targets, states, ops, xs, cin):
    logits, targets = logits.reshape(-1, 6), targets.reshape(-1, 6)
    errors = ((logits > 0) != targets.bool()).numpy()
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction='none').numpy()
    runs = carry_run_length(cin)

    def group(mask, **labels):
        n = int(mask.sum())
        return dict(labels, n=n, error=float(errors[mask, 5].mean()) if n else None,
                    bce=float(losses[mask, 5].mean()) if n else None)

    return {'n': len(states), 'exact': float((~errors.any(1)).mean()),
            'bit_accuracy': (1 - errors.mean(0)).tolist(), 'bit_bce': losses.mean(0).tolist(),
            'by_operation_carry': [group((ops == op) & (cin[:, 5] == c), op=int(op), carry=int(c))
                                   for op in (1, -1) for c in (0, 1)],
            'by_carry_run': [group(runs[:, 5] == n, run=n) for n in range(6)],
            'by_input_bits': [group((ops == op) & (((states >> 5) & 1) == s) &
                                   (((xs >> 5) & 1) == x) & (cin[:, 5] == c),
                                   op=op, state_bit=s, x_bit=x, carry=c)
                              for op in (1, -1) for s in (0, 1) for x in (0, 1) for c in (0, 1)],
            'by_state': [group(states == s, state=s) for s in range(64)],
            'by_x': [group(xs == x, x=x) for x in range(64)]}


@torch.no_grad()
def analyze(directory, output, device='cpu'):
    directory, output = Path(directory), Path(output)
    identity = {'run': str(directory.resolve()), 'files': {f: file_hash(directory / f)
                for f in ('best.pt', 'last.pt', 'graph.npz')}, 'source_sha256': source_fingerprint(),
                'device': device, 'splits': ['train', 'val'], 'protocol': 'uniform_triples_bit5_v1'}
    if output.exists():
        cached = read_json(output)
        if cached['identity'] != identity:
            raise ValueError(f'Inna diagnostyka w {output}')
        return cached
    result = {'identity': identity, 'checkpoints': {}}
    for filename in ('best.pt', 'last.pt'):
        model, ck = load_model(directory / filename, device)
        model.eval()
        cfg = TaskConfig(**ck['cfg']['task'])
        splits = Splits(cfg)
        data = exhaustive_sets(splits, cfg, model, selected=('train', 'val'))
        measurements = {}
        for name, batch in data.items():
            states, moves = np.nonzero(splits.criteria[name])
            ops, xs = MOVE_OP[moves], MOVE_X[moves]
            predictions = []
            for start in range(0, len(states), 128):
                v = model(batch['screens'][start:start+128].to(device),
                          batch['legs_in'][start:start+128].to(device)).cpu()
                if not torch.isfinite(v).all():
                    raise ValueError('Niefinitywne logity')
                predictions.append(v)
            measurements[name] = summarize(torch.cat(predictions), batch['targets'], states, ops, xs,
                                           carries(states, ops, xs))
        result['checkpoints'][filename] = {'step': ck['step'], 'splits': measurements}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, result)
    return result


def report(root, records):
    lines = ['# Diagnostyka najstarszego bitu', '',
             'Pełna enumeracja train/val; bez testów końcowych. Puste grupy mają n=0 i null w JSON.', '',
             '| Model | Checkpoint | Zbiór | Exact | Bit 5 accuracy | Bit 5 BCE |',
             '|---|---|---|---|---|---|']
    for name, record in records.items():
        for filename, ck in record['checkpoints'].items():
            for split, d in ck['splits'].items():
                lines.append(f"| {name} | {filename} | {split} | {d['exact']:.3f} | "
                             f"{d['bit_accuracy'][5]:.3f} | {d['bit_bce'][5]:.4f} |")
    for name, record in records.items():
        lines += ['', f'## {name}: last.pt, bit 5', '',
                  '| Zbiór | Operacja | Przeniesienie/pożyczka | n | Błąd | BCE |',
                  '|---|---|---|---|---|---|']
        for split, d in record['checkpoints']['last.pt']['splits'].items():
            for g in d['by_operation_carry']:
                error = f"{g['error']:.3f}" if g['n'] else '—'
                loss = f"{g['bce']:.4f}" if g['n'] else '—'
                lines.append(f"| {split} | {g['op']:+d} | {g['carry']} | {g['n']} | {error} | {loss} |")
    lines += ['', 'JSON zawiera także podział według długości łańcucha, bitów wejść, stanu i X.',
              'To opis błędów, nie dowód ich przyczyny ani podstawa do usuwania słabego ziarna.']
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def historical_runs():
    return {'parent_split2_seed2': Path('runs/late_stabilization/warmup_split2/seed2'),
            'low_split2_seed2': Path('runs/late_stabilization/confirm_split2/seed2'),
            'high_split2_seed2': Path('runs/weak_seed_control/control_split2/seed2'),
            'recovered_split2_seed0': Path('runs/weak_seed_control/control_split2/seed0')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('runs/bit5_diagnostics'))
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    a = ap.parse_args()
    torch.set_num_threads(1)
    records = {n: analyze(p, a.root / f'{n}.json', a.device) for n, p in historical_runs().items()}
    report(a.root, records)
    print(a.root / 'report.md')


if __name__ == '__main__':
    main()
