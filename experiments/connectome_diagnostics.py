"""Bounded, resumable train-only diagnosis of a completed full-graph pilot.

This is a separate experiment, not a continuation of the pilot's data stream.
The original model/optimizer are copied in memory; parent files are read-only.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.connectome_pilot import freeze, synchronize
from experiments.worker_monitor import watch_worker
from graphs.connectome import file_sha256
from scripts.prepare_connectome import lock, read_json, write_json
from task import Splits, TaskConfig, encode_screen, to_bits
from task.generator import MOVE_OP, MOVE_X
from train.checkpoints import atomic_save, load_checkpoint, model_from_checkpoint
from train.diagnostics import diagnose
from train.evaluation import evaluate, to_torch
from train.train import backward_batch, build_optimizer, load_config, runtime_info, source_fingerprint

PROTOCOL = {
    'version': 1, 'seed': 20261121, 'fixed_states': 4, 'fixed_moves': 8,
    'probe_examples': 64, 'eval_every': 25, 'checkpoint_every': 5,
    'threshold': 0.95, 'consecutive': 3, 'microbatch': 32,
    'scope': 'train-only diagnosis; memorization is NOT generalization or connectome_ready',
    'optimizer': 'inherit pilot AdamW state, LR and decay',
    'stop': '300 updates by default or 3 consecutive fixed-set evaluations >=95%; no automatic extension',
}


def select_cases(task):
    """4 x 8 grid forces repeated states AND instructions; only training pairs."""
    splits = Splits(task)
    rng = np.random.default_rng(PROTOCOL['seed'])
    candidates = np.flatnonzero(splits.criteria['train'].any(1))
    for _ in range(10000):
        states = rng.choice(candidates, PROTOCOL['fixed_states'], replace=False)
        bits = to_bits(states)
        if not ((bits.min(0) == 0) & (bits.max(0) == 1)).all():
            continue
        common = np.flatnonzero(splits.criteria['train'][states].all(0))
        add, sub = common[MOVE_OP[common] == 1], common[MOVE_OP[common] == -1]
        if min(len(add), len(sub)) < 4:
            continue
        moves = np.concatenate([rng.choice(add, 4, replace=False), rng.choice(sub, 4, replace=False)])
        fixed = [(int(s), int(m)) for s in states for m in moves]
        targets = to_bits([splits.next_state[s, m] for s, m in fixed])
        if ((targets.min(0) == 0) & (targets.max(0) == 1)).all():
            break
    else:
        raise ValueError('Nie udało się wybrać siatki train 4 stany × 8 instrukcji')
    excluded = set(fixed)
    available = [(int(s), int(m)) for s, m in zip(*np.nonzero(splits.criteria['train']))
                 if (int(s), int(m)) not in excluded]
    chosen = rng.choice(len(available), PROTOCOL['probe_examples'], replace=False)
    return {'fixed': [list(x) for x in fixed], 'probe': [list(available[i]) for i in chosen]}


def batch_from_cases(cases, task):
    s, m = np.asarray(cases).T
    splits = Splits(task)
    if not splits.criteria['train'][s, m].all():
        raise ValueError('Diagnostyka wymaga wyłącznie przykładów train')
    return to_torch({'screens': encode_screen(MOVE_OP[m], MOVE_X[m], task.screen_encoding)[:, None],
                     'legs_in': to_bits(s).astype(np.float32)[:, None],
                     'targets': to_bits(splits.next_state[s, m]).astype(np.float32)[:, None],
                     'measure': np.ones((len(s), 1), dtype=bool)}, 'cpu')


def inspect_parent(parent):
    ck = load_checkpoint(parent / 'last.pt')
    result = read_json(parent / 'results.json')
    cfg = load_config(parent / 'config.yaml')
    if (result['status'] != 'complete' or ck['step'] != result['steps']
            or ck['step'] != cfg['train']['steps'] or ck['cfg'] != cfg
            or ck['source_sha256'] != result['source_sha256']
            or ck['graph_artifact']['sha256'] != result['graph_sha256']
            or ck['graph_artifact']['file'] != 'graph.npz'
            or ck['last_eval']['val'] != result['final']['val']):
        raise ValueError('Niezgodny lub nieukończony pilotaż')
    if (cfg['model']['name'] != 'rate' or not cfg['model'].get('reset_each_step')
            or cfg['model'].get('sparse_backend') != 'fixed_csr'
            or cfg['task']['legs_mode'] != 'teacher' or cfg['task']['screen_encoding'] != 'binary'
            or cfg['task'].get('screen_noise', 0) != 0
            or cfg['train']['lr_schedule'] != 'constant' or ck.get('scheduler') is not None
            or cfg['train'].get('evaluate_tests', True)):
        raise ValueError('Wymagany ukończony pilotaż Rate/CSR/binary/teacher/reset, stały LR, bez testów')
    info = {'directory': str(parent), 'step': ck['step'], 'source_sha256': ck['source_sha256'],
            'graph_sha256': ck['graph_artifact']['sha256'],
            'files': {f: file_sha256(parent / f) for f in ('last.pt', 'graph.npz', 'config.yaml', 'results.json')}}
    return ck, info


def prepare_suite(parent, root, device, steps, timeout, *, continuation=None):
    parent, root = Path(parent).resolve(), Path(root).resolve()
    if root == parent or root in parent.parents or parent in root.parents:
        raise ValueError('Wyniki diagnostyki muszą być poza katalogiem rodzica')
    ck, info = inspect_parent(parent)
    suite = {'protocol': PROTOCOL, 'parent': info, 'source_sha256': source_fingerprint(),
             'device': device, 'steps': steps, 'timeout': timeout,
             'cases': select_cases(TaskConfig(**ck['cfg']['task']))}
    if continuation is not None:
        directory = Path(continuation).resolve()
        if root == directory or root in directory.parents or directory in root.parents:
            raise ValueError('Kontynuacja wymaga osobnego katalogu poza poprzednią diagnostyką')
        old = read_json(directory / 'results.json')
        old_suite = read_json(directory / 'suite.json')
        state = load_checkpoint(directory / 'last.pt')
        if (old['status'] != 'diagnostic_complete' or old['stop_reason'] != 'budget_exhausted'
                or old['memorization_passed'] or state['step'] != old['steps']
                or state['step'] != old_suite['steps'] or state['step'] >= steps
                or state['suite'] != old_suite or old['suite'] != old_suite
                or old_suite['parent'] != info or old_suite['protocol'] != PROTOCOL
                or old_suite['cases'] != suite['cases'] or old_suite['device'] != device
                or state['history'][-1]['step'] != state['step']
                or state['history'][-1]['fixed'] != old['final_fixed']):
            raise ValueError('Niezgodna lub nieukończona diagnostyka źródłowa')
        suite['continuation'] = {'directory': str(directory), 'step': state['step'],
                                 'source_sha256': old_suite['source_sha256'],
                                 'files': {f: file_sha256(directory / f)
                                           for f in ('last.pt', 'suite.json', 'results.json')}}
    if root.exists() and not (root / 'suite.json').exists() and any(p.name != '.lock' for p in root.iterdir()):
        raise ValueError('Niepusty katalog bez suite.json; wybierz nowy --root')
    root.mkdir(parents=True, exist_ok=True)
    freeze(root / 'suite.json', suite)
    return ck, suite


def input_diagnostics(model, data, activity):
    """Matched interventions and parameter/input gradients of the same BCE.

    Shuffled inputs retain the original targets: these are interventions, not
    new arithmetic examples and not accuracy on a held-out split.
    """
    device = next(model.parameters()).device
    n = len(data['screens'])
    size = PROTOCOL['microbatch']
    shifted = {k: v.roll(1, 0) for k, v in data.items()}
    logits = {k: [] for k in ('original', 'screen_shuffled', 'state_shuffled')}
    model.eval()
    with torch.no_grad():
        for start in range(0, n, size):
            s = data['screens'][start:start + size].to(device)
            l = data['legs_in'][start:start + size].to(device)
            for name, sc, le in (
                ('original', s, l),
                ('screen_shuffled', shifted['screens'][start:start + size].to(device), l),
                ('state_shuffled', s, shifted['legs_in'][start:start + size].to(device))):
                activity('input_intervention', intervention=name, examples_complete=start)
                out = model(sc, le)
                if not torch.isfinite(out).all():
                    raise FloatingPointError('Niefinitywne logity diagnostyki')
                logits[name].append(out.cpu())
    logits = {k: torch.cat(v) for k, v in logits.items()}
    target = data['targets']
    metrics = {}
    for name, out in logits.items():
        correct = (out > 0) == target.bool()
        metrics[name] = {'loss': float(F.binary_cross_entropy_with_logits(out, target)),
                         'exact': float(correct.all(-1).float().mean()),
                         'bit_acc': correct.float().mean((0, 1)).tolist(),
                         'mean_abs_logit_change_by_bit': (out - logits['original']).abs().mean((0, 1)).tolist()}
    model.zero_grad(set_to_none=True)
    input_grads = {'screens': [], 'legs_in': []}
    for start in range(0, n, size):
        activity('input_and_parameter_gradients', examples_complete=start)
        b = {k: v[start:start + size].to(device) for k, v in data.items()}
        for k in input_grads:
            b[k] = b[k].detach().requires_grad_(True)
        loss = F.binary_cross_entropy_with_logits(model(b['screens'], b['legs_in']), b['targets'])
        (loss * (len(b['screens']) / n)).backward()
        for k in input_grads:
            if b[k].grad is None or not torch.isfinite(b[k].grad).all():
                raise FloatingPointError(f'Brak lub niefinitywny gradient wejścia {k}')
            input_grads[k].append(b[k].grad.detach().cpu())
    gradients = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            gradients[name] = {'connected': False}
            continue
        if not torch.isfinite(p.grad).all():
            raise FloatingPointError(f'Niefinitywny gradient parametru {name}')
        norm = float(p.grad.norm())
        gradients[name] = {'connected': True, 'norm': norm, 'rms': norm / math.sqrt(p.numel()),
                           'norm_over_parameter_norm': norm / max(float(p.detach().norm()), 1e-12)}
    result = {'n_examples': n, 'metrics': metrics, 'parameter_gradients': gradients,
              'input_gradient_rms': {k: float(torch.cat(v).square().mean().sqrt()) for k, v in input_grads.items()},
              'changed_fraction': {k: float((data[k] != shifted[k]).any(-1).float().mean()) for k in input_grads},
              'scope': 'train-only matched interventions; gradient of mean BCE before clipping; no causal proof'}
    activity('dynamics')
    result['dynamics'] = diagnose(model, {k: v[:4].to(device) for k, v in data.items()})
    model.zero_grad(set_to_none=True)
    return result


def memorized(history):
    checks = [r for r in history if r['step'] > 0]
    return (len(checks) >= PROTOCOL['consecutive']
            and all(r['fixed']['exact'] >= PROTOCOL['threshold'] for r in checks[-PROTOCOL['consecutive']:]))


def run_diagnostics(parent, root, device='cuda', steps=300, timeout=900.0, *, stop_after=None, continuation=None):
    """stop_after is a test hook; checkpoints retain the predeclared total budget."""
    root = Path(root).resolve()
    parent = Path(parent).resolve()
    ck, suite = prepare_suite(parent, root, device, steps, timeout, continuation=continuation)
    if (root / 'results.json').exists():
        result = read_json(root / 'results.json')
        if result['suite'] != suite:
            raise ValueError('Niezgodny raport diagnostyki')
        return result

    def activity(phase, **values):
        write_json(root / 'activity.json', {'phase': phase, 'updated_unix': time.time(), **values})

    torch.set_num_threads(ck['cfg']['train'].get('num_threads', 10))
    activity('loading_full_graph')
    # Explicit branch accepts an older parent's source hash; own resume pins new code.
    model = model_from_checkpoint(ck, parent / 'last.pt', device)
    model.reset_chunk_size = PROTOCOL['microbatch']
    optimizer = build_optimizer(model, ck['cfg']['train'])
    optimizer.load_state_dict(ck['optimizer'])
    task = TaskConfig(**ck['cfg']['task'])
    data = {k: batch_from_cases(v, task) for k, v in suite['cases'].items()}
    fixed = {k: v.to(device) for k, v in data['fixed'].items()}
    write_json(root / 'environment.json', runtime_info(torch.device(device)))

    state_path = root / 'last.pt'
    step, seconds, history, durations = 0, 0.0, [], []
    state = None
    if state_path.exists() or continuation is not None:
        state = load_checkpoint(state_path if state_path.exists() else Path(continuation) / 'last.pt')
        if state_path.exists() and state['suite'] != suite:
            raise ValueError('Checkpoint diagnostyki nie zgadza się z protokołem')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        step, seconds, history, durations = (state[k] for k in ('step', 'seconds', 'history', 'durations'))
    before = root / 'inputs_before.json'
    if not before.exists():
        # If interrupted before writing this report, no local updates have begun.
        write_json(before, input_diagnostics(model, data['probe'], activity))
    print(f'Diagnostyka pełnego grafu: wznowienie {step}/{steps}, stałe 32 przykłady train.', flush=True)

    def evaluate_fixed():
        activity('fixed_evaluation', step=step)
        return evaluate(model, data['fixed'], PROTOCOL['microbatch'])

    def save():
        activity('checkpoint', step=step)
        atomic_save({'suite': suite, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                     'step': step, 'seconds': seconds, 'history': history, 'durations': durations}, state_path)
        write_json(root / 'history.json', history)

    if state is not None and not state_path.exists():
        save()
    if not history:
        history.append({'step': 0, 'fixed': evaluate_fixed()})
        save()
    while step < steps and not memorized(history):
        if stop_after is not None and step >= stop_after:
            save()
            return {'status': 'paused', 'step': step}
        synchronize(device)
        start = time.perf_counter()
        step += 1
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = backward_batch(model, fixed, PROTOCOL['microbatch'],
                              lambda phase, done, total: activity(phase, step=step, examples_complete=done, total=total))
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), ck['cfg']['train']['grad_clip'], error_if_nonfinite=True))
        optimizer.step()
        if not all(torch.isfinite(p).all().item() for p in model.parameters()):
            raise FloatingPointError('Niefinitywne parametry po aktualizacji')
        synchronize(device)
        elapsed = time.perf_counter() - start
        durations.append(elapsed)
        seconds += elapsed
        print(f'  krok {step}/{steps}: loss={loss:.5f}, gradient={norm:.5g}, czas={elapsed:.2f} s', flush=True)
        if step == 5:
            estimate = statistics.median(durations) * (steps - step) / 60
            write_json(root / 'timing.json', {'step_seconds_median': statistics.median(durations),
                                             'remaining_training_minutes': estimate,
                                             'note': 'excludes evaluations, diagnostics, loading and interruptions'})
            print(f'  Pozostałe aktualizacje: około {estimate:.1f} min + oceny i diagnostyka.', flush=True)
        if step % PROTOCOL['eval_every'] == 0 or step == steps:
            history.append({'step': step, 'fixed': evaluate_fixed(), 'train_loss_before_update': loss, 'grad_norm': norm})
            print(f"  Stały zbiór: exact={history[-1]['fixed']['exact']:.2%}, loss={history[-1]['fixed']['loss']:.5f}", flush=True)
        if step % PROTOCOL['checkpoint_every'] == 0 or step == steps or memorized(history):
            save()
    save()
    after = input_diagnostics(model, data['probe'], activity)
    write_json(root / 'inputs_after.json', after)
    targets = data['fixed']['targets']
    majority = (targets.mean((0, 1)) >= 0.5).float()
    correct = targets == majority
    passed = memorized(history)
    result = {'status': 'diagnostic_complete', 'suite': suite, 'steps': step,
              'stop_reason': 'memorization_sustained' if passed else 'budget_exhausted',
              'memorization_passed': passed, 'initial_fixed': history[0]['fixed'], 'final_fixed': history[-1]['fixed'],
              'best_fixed_exact': max(r['fixed']['exact'] for r in history), 'training_seconds': seconds,
              'step_seconds_median': statistics.median(durations) if durations else None,
              'fixed_majority_baseline': {'exact': float(correct.all(-1).float().mean()),
                                         'bit_acc': correct.float().mean((0, 1)).tolist()},
              'probe_before': read_json(before), 'probe_after': after,
              'next_step': 'review input signal, gradients, fixed-set fit and cost before long training; no automatic launch'}
    if continuation is not None:
        start_step = suite['continuation']['step']
        result['continuation_start'] = next(r for r in history if r['step'] == start_step)
        result['additional_steps'] = step - start_step
        result['additional_training_seconds'] = seconds - read_json(Path(continuation) / 'results.json')['training_seconds']
    lines = ['# Diagnostyka pełnego connectomu przed checkpointem', '',
             f"Status: diagnostic_complete; zapamiętanie potwierdzone: {passed}.",
             f"Kroki: {step}/{steps}. Stały zbiór: {history[0]['fixed']['exact']:.2%} → {history[-1]['fixed']['exact']:.2%}.",
             f"Strata: {history[0]['fixed']['loss']:.5f} → {history[-1]['fixed']['loss']:.5f}.", '',
             '32 przykłady train (4 stany × 8 instrukcji), cały graf. Osobne 64 przykłady train do diagnostyki.',
             'Brak testów końcowych. Zapamiętanie nie dowodzi generalizacji; brak sukcesu w limicie nie dowodzi niemożliwości uczenia.',
             'Szczegóły wpływu wejść, gradientów i dynamiki: inputs_before.json oraz inputs_after.json.',
             'Oryginalny pilotaż zachowany; tej gałęzi nie używamy jako punktu startowego głównego treningu.',
             'Następny krok: analiza, checkpoint prezentacyjny, następnie długi trening po ustaleniu ustawień i budżetu.']
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(root / 'results.json', result)
    activity('complete', step=step)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--parent', type=Path, default=Path('runs/connectome_pilot_v2/rate_full_malecns_pilot/seed0'))
    ap.add_argument('--root', type=Path, default=Path('runs/connectome_diagnostics_v1'))
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--no-progress-timeout', type=float, default=900.0)
    ap.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.steps < 25 or a.steps % 25:
        ap.error('steps musi być dodatnią wielokrotnością 25')
    if not math.isfinite(a.no_progress_timeout) or a.no_progress_timeout <= 0:
        ap.error('Timeout musi być dodatni i skończony')
    if a.device == 'cuda' and not torch.cuda.is_available():
        ap.error('Brak CUDA; uruchom na laptopie GPU')
    parent, root = a.parent.resolve(), a.root.resolve()
    if root == parent or root in parent.parents or parent in root.parents:
        ap.error('Wybierz osobny katalog wyników poza rodzicem')
    with (nullcontext() if a.worker else lock(root / '.lock')):
        if a.worker:
            result = run_diagnostics(parent, root, a.device, a.steps, a.no_progress_timeout)
            print(f"Zakończono: {result['stop_reason']}. Raport: {root / 'report.md'}", flush=True)
        else:
            watch_worker([sys.executable, '-u', '-m', 'experiments.connectome_diagnostics', '--worker',
                          '--parent', str(parent), '--root', str(root), '--device', a.device,
                          '--steps', str(a.steps), '--no-progress-timeout', str(a.no_progress_timeout)],
                         root, 'diagnostics', timeout=a.no_progress_timeout)


if __name__ == '__main__':
    main()
