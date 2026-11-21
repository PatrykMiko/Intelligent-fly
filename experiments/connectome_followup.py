"""Full-batch timing (32 vs 128) and explicit continuation of fixed-set diagnosis."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
from pathlib import Path
import statistics
import sys
import time
import math

import numpy as np
import torch

from experiments.connectome_diagnostics import prepare_suite, run_diagnostics
from experiments.connectome_pilot import freeze, memory, synchronize
from experiments.worker_monitor import watch_worker
from scripts.prepare_connectome import lock, read_json, write_json
from task import TaskConfig, Splits, make_batch
from train.checkpoints import model_from_checkpoint
from train.evaluation import to_torch
from train.train import backward_batch, build_optimizer, runtime_info

BENCHMARK = {'version': 1, 'chunks': [32, 128], 'warmup': 1, 'timed': 3, 'seed': 20261122,
             'gradient_rtol': 1e-4, 'gradient_atol': 1e-6,
             'scope': 'same pilot weights/AdamW, same train batches, full effective batch; no test selection'}


def prepare(source, root, device, steps, timeout):
    source, root = Path(source).resolve(), Path(root).resolve()
    parent = Path(read_json(source / 'suite.json')['parent']['directory'])
    for directory in (source, parent):
        if root == directory or root in directory.parents or directory in root.parents:
            raise ValueError('Wybierz osobny katalog, poza źródłowymi wynikami')
    if root.exists() and not (root / 'suite.json').exists():
        # A crash after preparing fit/ but before the top-level manifest is recoverable;
        # prepare_suite validates the child manifest before reuse.
        if any(p.name not in ('.lock', 'fit') for p in root.iterdir()):
            raise ValueError('Niepusty katalog bez protokołu; wybierz nowy --root')
    ck, suite = prepare_suite(parent, root / 'fit', device, steps, timeout, continuation=source)
    manifest = {'fit': suite, 'benchmark': BENCHMARK}
    freeze(root / 'suite.json', manifest)
    return ck, manifest


def benchmark(source, root, device, steps, timeout):
    root = Path(root).resolve()
    ck, manifest = prepare(source, root, device, steps, timeout)
    path = root / 'benchmark.json'
    if path.exists():
        result = read_json(path)
        if result['manifest'] != manifest:
            raise ValueError('Niezgodny pomiar')
        return result

    def activity(phase, **values):
        write_json(root / 'activity.json', {'phase': phase, 'updated_unix': time.time(), **values})

    activity('loading_full_graph')
    torch.set_num_threads(ck['cfg']['train'].get('num_threads', 10))
    parent = Path(manifest['fit']['parent']['directory'])
    model = model_from_checkpoint(ck, parent / 'last.pt', device)
    task = TaskConfig(**ck['cfg']['task'])
    splits = Splits(task)
    batch_size = ck['cfg']['train']['batch_size']
    rows, reference = [], None
    print(f'Pomiar pełnego batcha: {batch_size} × {task.seq_len} instrukcji.', flush=True)
    for chunk in BENCHMARK['chunks']:
        model.load_state_dict(ck['model'])
        model.reset_chunk_size = chunk
        model.train()
        optimizer = build_optimizer(model, ck['cfg']['train'])
        optimizer.load_state_dict(copy.deepcopy(ck['optimizer']))
        rng = np.random.default_rng(BENCHMARK['seed'])
        if device == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        samples, max_difference = [], 0.0
        for i in range(BENCHMARK['warmup'] + BENCHMARK['timed']):
            synchronize(device)
            start = time.perf_counter()
            batch = to_torch(make_batch(splits, 'train', batch_size, task, rng), device)
            optimizer.zero_grad(set_to_none=True)
            loss = backward_batch(model, batch, chunk,
                lambda phase, done, total: activity(phase, chunk=chunk, update=i + 1,
                                                    instructions_complete=done, instructions_total=total))
            # Compare gradients at exactly the same starting weights and batch.
            # CPU copying is restricted to the excluded warmup update.
            if i == 0:
                gradients = {name: p.grad.detach().cpu().clone() for name, p in model.named_parameters()
                             if p.requires_grad and p.grad is not None}
                if reference is None:
                    reference = gradients
                else:
                    if set(reference) != set(gradients):
                        raise ValueError('Porcjowanie zmieniło dostępne gradienty')
                    for name, grad in gradients.items():
                        max_difference = max(max_difference, float((grad - reference[name]).abs().max()))
                        if not torch.allclose(grad, reference[name], rtol=BENCHMARK['gradient_rtol'],
                                              atol=BENCHMARK['gradient_atol']):
                            raise ValueError(f'Niezgodny gradient przy zmianie porcji: {name}')
            torch.nn.utils.clip_grad_norm_(model.parameters(), ck['cfg']['train']['grad_clip'], error_if_nonfinite=True)
            optimizer.step()
            if not all(torch.isfinite(p).all().item() for p in model.parameters()):
                raise FloatingPointError('Niefinitywne parametry pomiaru')
            synchronize(device)
            elapsed = time.perf_counter() - start
            if i >= BENCHMARK['warmup']:
                samples.append(elapsed)
            print(f'  porcja {chunk}, aktualizacja {i + 1}/4: {elapsed:.2f} s, loss={loss:.5f}'
                  + (' (rozgrzewka + kontrola gradientów)' if i == 0 else ''), flush=True)
        rows.append({'chunk': chunk, 'step_seconds_samples': samples,
                     'step_seconds_median': statistics.median(samples), 'memory_bytes': memory(device),
                     'max_abs_gradient_difference_from_32': max_difference})
        optimizer.zero_grad(set_to_none=True)
        del optimizer, batch
    result = {'status': 'benchmark_complete', 'manifest': manifest,
              'runtime': runtime_info(torch.device(device)),
              'batch_episodes': batch_size, 'instructions_per_update': batch_size * task.seq_len,
              'gradient_equivalent': True, 'rows': rows,
              'speedup_32_over_128': rows[1]['step_seconds_median'] / rows[0]['step_seconds_median'],
              'scope': '3 timed updates each; short measurement, not sustained thermal performance'}
    write_json(path, result)
    activity('benchmark_complete')
    return result


def report(root):
    root = Path(root)
    b, f = read_json(root / 'benchmark.json'), read_json(root / 'fit/results.json')
    start = f['continuation_start']
    lines = ['# Kontynuacja diagnostyki i koszt pełnego batcha', '',
             f"Stały zbiór: krok {start['step']} → {f['steps']}; exact {start['fixed']['exact']:.2%} → {f['final_fixed']['exact']:.2%}.",
             f"Strata: {start['fixed']['loss']:.5f} → {f['final_fixed']['loss']:.5f}.",
             f"Utrzymane zapamiętanie ≥95%: {f['memorization_passed']}; stop: {f['stop_reason']}.", '',
             f"Pełny batch: {b['instructions_per_update']} instrukcji; zgodność gradientów: {b['gradient_equivalent']}."]
    for row in b['rows']:
        lines.append(f"- Porcja {row['chunk']}: mediana {row['step_seconds_median']:.2f} s/aktualizację.")
    lines += ['', 'Wynik zapamiętania nie potwierdza generalizacji. Trzy pomiary czasu nie gwarantują wydajności wielodniowej.',
              'Nie uruchomiono długiego treningu. Nie używamy gałęzi dopasowanej do 32 przykładów do jego inicjalizacji.',
              'Następny krok: analiza wyników, ustawienia i budżet długiego treningu oraz checkpoint prezentacyjny.']
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(root / 'results.json', {'status': 'followup_complete', 'benchmark': b,
                                      'fit': {k: f[k] for k in ('steps', 'additional_steps', 'memorization_passed',
                                                               'stop_reason', 'continuation_start', 'final_fixed')}})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path('runs/connectome_diagnostics_v1'))
    ap.add_argument('--root', type=Path, default=Path('runs/connectome_followup_v1'))
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--steps', type=int, default=1000)
    ap.add_argument('--no-progress-timeout', type=float, default=900.0)
    ap.add_argument('--worker', choices=['benchmark', 'fit'], help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.steps < 25 or a.steps % 25 or not math.isfinite(a.no_progress_timeout) or a.no_progress_timeout <= 0:
        ap.error('steps musi być dodatnią wielokrotnością 25, timeout dodatni i skończony')
    if a.device == 'cuda' and not torch.cuda.is_available():
        ap.error('Uruchom na laptopie z CUDA')
    source, root = a.source.resolve(), a.root.resolve()
    parent = Path(read_json(source / 'suite.json')['parent']['directory'])
    for directory in (source, parent):
        if root == directory or root in directory.parents or directory in root.parents:
            ap.error('Wybierz osobny katalog wyników')
    with (nullcontext() if a.worker else lock(root / '.lock')):
        if a.worker == 'benchmark':
            benchmark(source, root, a.device, a.steps, a.no_progress_timeout)
        elif a.worker == 'fit':
            prepare(source, root, a.device, a.steps, a.no_progress_timeout)
            run_diagnostics(parent, root / 'fit', a.device, a.steps, a.no_progress_timeout, continuation=source)
        else:
            for stage in ('benchmark', 'fit'):
                command = [sys.executable, '-u', '-m', 'experiments.connectome_followup', '--worker', stage,
                           '--source', str(source), '--root', str(root), '--device', a.device,
                           '--steps', str(a.steps), '--no-progress-timeout', str(a.no_progress_timeout)]
                watch_worker(command, root if stage == 'benchmark' else root / 'fit', stage,
                             timeout=a.no_progress_timeout)
            report(root)
            print(f'Zakończono. Raport: {root / "report.md"}', flush=True)


if __name__ == '__main__':
    main()
