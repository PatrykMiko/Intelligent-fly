"""Trening z walidacją, telemetrią, przenośnymi checkpointami i wznawianiem.

python -m train.train --config experiments/configs/rate_best.yaml --set name=nowy_bieg
python -m train.train --resume runs/nowy_bieg/seed0
Opcjonalnie train.early_stopping: {patience: 20, min_delta: 0.001, monitor: val_loss}.
Stan early stoppingu jest zapisywany i wznawiany razem z optymalizatorem.
Testy są odroczone do scripts.eval_checkpoints; train.evaluate_tests=true włącza je po treningu.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from models import build_model_from_cfg, count_params
from task import Splits, TaskConfig, make_batch
from train.checkpoints import atomic_save, load_checkpoint, model_from_checkpoint
from train.diagnostics import diagnose
from train.evaluation import EVAL_SPLITS, PROTOCOLS, evaluate, make_eval_sets, to_torch
from train.validation_gate import ValidationGate

LN2 = float(np.log(2.0))


def deep_set(d: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    if any(not k for k in keys):
        raise ValueError(f"Niepoprawny klucz: {dotted}")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load_config(path, overrides=()) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"Nadpisanie musi mieć postać klucz=wartość: {item}")
        deep_set(cfg, key, yaml.safe_load(raw))
    return cfg


def build_optimizer(model, tcfg):
    lr, wd = float(tcfg.get("lr", 3e-3)), float(tcfg.get("weight_decay", 0))
    if lr <= 0 or wd < 0:
        raise ValueError("lr musi być dodatni, a weight_decay nieujemny")
    excl = list(tcfg.get("wd_exclude") or [])
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        scale = 1.0
        if name in ("gain", "alpha_logit", "bias", "b_out"):
            scale = float(tcfg.get("dynamics_lr_scale", 1.0))
        if name == "gain":
            scale = float(tcfg.get("gain_lr_scale", scale))
        if scale <= 0:
            raise ValueError("Skale learning rate muszą być dodatnie; do zamrożenia gain użyj model.train_gain=false")
        decay = 0.0 if any(e in name for e in excl) else wd
        groups.setdefault((decay, scale), []).append(p)
    params = [{"params": groups[key], "weight_decay": key[0], "lr": lr * key[1],
               "group_name": f"wd{key[0]:g}_scale{key[1]:g}"}
              for key in sorted(groups, reverse=True)]
    cls = torch.optim.AdamW if wd > 0 else torch.optim.Adam
    return cls(params, lr=lr)


def source_fingerprint():
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for directory in ("train", "models", "graphs", "task", "scripts", "experiments"):
        for p in sorted((root / directory).rglob("*.py")):
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def runtime_info(device):
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
            "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "threads": torch.get_num_threads(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_version": torch.version.cuda, "git_commit": commit, "source_sha256": source_fingerprint()}


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _trim_csv(path, step):
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = [r for r in reader if int(r["step"]) <= step]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def backward_batch(model, batch, microbatch_size, progress=None):
    """Suma ważonych strat daje ten sam gradient co cały batch. Resetowany Rate porcjuje instrukcje."""
    data = {k: batch[k] for k in ("screens", "legs_in", "targets")}
    if getattr(model, "reset_each_step", False):
        data = {k: v.reshape(-1, 1, v.shape[-1]) for k, v in data.items()}
    n = len(data["screens"])
    chunk = microbatch_size or n
    total_loss = 0.0
    for i in range(0, n, chunk):
        if progress: progress("forward", i, n)
        logits = model(data["screens"][i:i + chunk], data["legs_in"][i:i + chunk])
        loss = nn.functional.binary_cross_entropy_with_logits(logits, data["targets"][i:i + chunk])
        if not torch.isfinite(loss):
            raise FloatingPointError("Niefinitywna strata treningowa")
        weighted = loss * (len(logits) / n)
        if progress: progress("backward", i, n)
        weighted.backward()
        total_loss += float(weighted.detach())
        if progress: progress("microbatch_complete", min(i + chunk, n), n)
    return total_loss


def run(cfg: dict, *, resume: bool = False, stop_after: int | None = None) -> dict:
    cfg = copy.deepcopy(cfg)
    seed = int(cfg.get("seed", 0))
    run_dir = Path(cfg.get("out_dir", "runs")) / cfg["name"] / f"seed{seed}"
    if not resume and run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Katalog przebiegu nie jest pusty: {run_dir}. Ustaw inną name lub out_dir, aby zachować istniejące wyniki.")
    tcfg = cfg["train"]
    tcfg.setdefault("eval_protocol", "independent_v2")
    tcfg.setdefault("evaluate_tests", False)
    steps = None if tcfg["steps"] is None else int(tcfg["steps"])
    bs = int(tcfg.get("batch_size", 128))
    eval_every, log_every = int(tcfg.get("eval_every", 250)), int(tcfg.get("log_every", 50))
    n_eval, chunk = int(tcfg.get("eval_episodes", 512)), int(tcfg.get("eval_chunk", 64))
    microbatch = int(tcfg.get("microbatch_size", 0))
    diag_size = int(tcfg.get("diagnostic_batch_size", 4))
    checkpoint_every = int(tcfg.get("checkpoint_every", eval_every))
    show_progress = bool(tcfg.get("progress", False))
    clip = float(tcfg.get("grad_clip", 1))
    schedule = tcfg.get("lr_schedule", "constant")
    if (steps is not None and steps < 1) or min(bs, eval_every, log_every, n_eval, chunk, diag_size, checkpoint_every) < 1 or microbatch < 0 or clip < 0:
        raise ValueError("Niepoprawne rozmiary, interwały lub grad_clip")
    if schedule not in ("constant", "cosine", "validation_gate") or tcfg["eval_protocol"] not in PROTOCOLS:
        raise ValueError("Nieznany harmonogram lub protokół ewaluacji")
    es = tcfg.get("early_stopping") or None
    if steps is None and (not es or schedule != "constant"):
        raise ValueError("steps: null wymaga early stoppingu i stałego LR")
    monitor = (es or {}).get("monitor", "val_exact")
    es_patience = (es or {}).get("patience", 20)
    es_delta = float((es or {}).get("min_delta", 0.0))
    if monitor not in ("val_loss", "val_exact"):
        raise ValueError("early_stopping.monitor musi być val_loss albo val_exact")
    if es and (not isinstance(es_patience, int) or isinstance(es_patience, bool)
               or es_patience < 1 or not math.isfinite(es_delta) or es_delta < 0):
        raise ValueError("early_stopping wymaga dodatniego patience i skończonego min_delta >= 0")
    if es and schedule == "validation_gate":
        raise ValueError("early_stopping i validation_gate wymagają osobnych protokołów")
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after musi być dodatni")
    if "num_threads" in tcfg:
        torch.set_num_threads(int(tcfg["num_threads"]))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = cfg.get("device", "auto")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if dev == "auto" else dev)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA jest niedostępna. Zainstaluj PyTorch z CUDA lub ustaw device=cpu.")
    task_cfg = TaskConfig(**cfg.get("task", {}))
    splits = Splits(task_cfg)
    ck = load_checkpoint(run_dir / "last.pt") if resume else None
    gate = ValidationGate(tcfg, ck.get('validation_gate') if ck else None) if schedule == 'validation_gate' else None
    if gate and ck and 'validation_gate' not in ck:
        raise ValueError('Brak stanu validation_gate w checkpointcie')
    es_state = {"best_score": None, "bad_evals": 0, "stopped": False}
    if es and ck:
        if "early_stopping" not in ck:
            raise ValueError("Brak stanu early_stopping w checkpointcie")
        es_state = copy.deepcopy(ck["early_stopping"])
    code_hash = source_fingerprint()
    if ck and ck.get("source_sha256", code_hash) != code_hash:
        raise ValueError("Kod zmienił się od zapisu checkpointu; przywróć wersję kodu albo rozpocznij nowy bieg")
    if ck and ck["cfg"] != cfg:
        raise ValueError("Wznowienie wymaga dokładnie tej samej konfiguracji, także liczby kroków")
    if ck and "optimizer" not in ck:
        raise ValueError("Historyczny checkpoint nie zawiera optymalizatora; nie można wznowić dokładnie")
    model = model_from_checkpoint(ck, run_dir / "last.pt", device) if ck else build_model_from_cfg(cfg).to(device)
    opt = build_optimizer(model, tcfg)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps) if schedule == "cosine" else None
    start, best_val, best_step, best_metrics, elapsed = 0, -1.0, 0, {}, 0.0
    run_dir.mkdir(parents=True, exist_ok=True)
    def progress(phase, step=0, completed=0, total=0):
        if show_progress:
            write_json(run_dir / "progress.json", {"phase": phase, "step": step, "total_steps": steps,
                       "instructions_complete": completed, "instructions_total": total, "updated_unix": time.time()})
    progress("preparing_graph", start)
    graph_artifact = ck.get("graph_artifact") if ck else None
    if not resume:
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        write_json(run_dir / "environment.json", runtime_info(device))
        if hasattr(model, "graph"):
            from graphs.diagnostics import graph_report
            model.graph.save(run_dir / "graph.npz")
            graph_artifact = {"file": "graph.npz", "sha256": model.graph.fingerprint()}
            write_json(run_dir / "graph_report.json", graph_report(model.graph, model.K))
    if ck:
        opt.load_state_dict(ck["optimizer"])
        if sched:
            sched.load_state_dict(ck["scheduler"])
        rng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda" and ck.get("cuda_rng"):
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start, best_val, best_step = ck["step"], ck["best_val_exact"], ck["best_step"]
        best_metrics, elapsed = ck["best_metrics"], ck["seconds"]
        for filename in ("metrics.csv", "telemetry.csv"):
            _trim_csv(run_dir / filename, start)
    # Oddzielny RNG diagnostyki; ewaluacja na CPU, na GPU przenosimy tylko aktualną porcję.
    diag = to_torch(make_batch(splits, "train", diag_size, task_cfg,
                              np.random.default_rng(87654 + task_cfg.split_seed)), device)
    val_sets = make_eval_sets(splits, task_cfg, n_eval, "cpu", tcfg["eval_protocol"], selected=("val",))
    t0 = time.perf_counter()
    last_eval = ck.get("last_eval", {}) if ck else {}

    def checkpoint(step):
        payload = {"format_version": 2, "source_sha256": code_hash, "model": model.state_dict(), "cfg": cfg, "step": step,
                   "optimizer": opt.state_dict(), "scheduler": sched.state_dict() if sched else None,
                   "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                   "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                   "best_val_exact": best_val, "best_step": best_step, "best_metrics": best_metrics,
                   "last_eval": last_eval, "seconds": elapsed + time.perf_counter() - t0}
        if graph_artifact:
            payload["graph_artifact"] = graph_artifact
        if ck and "lineage" in ck:
            payload["lineage"] = ck["lineage"]
        if es:
            payload["early_stopping"] = copy.deepcopy(es_state)
        if gate:
            payload['validation_gate'] = copy.deepcopy(gate.state)
        return payload

    fields = ["step", "split", "loss", "exact", "n_steps"] + [f"bit{i}" for i in range(6)]
    diag_fields = ["step", "grad_norm", "seconds"] + [f"lr/{g['group_name']}" for g in opt.param_groups] + list(diagnose(model, diag))
    step = start
    step_suffix = "" if steps is None else f"/{steps}"
    print(f"[{cfg['name']} seed={seed}] {count_params(model):,} parametrów, {device}, krok {start}{step_suffix}", flush=True)
    with (run_dir / "metrics.csv").open("a" if resume else "w", newline="", encoding="utf-8") as mf, \
         (run_dir / "telemetry.csv").open("a" if resume else "w", newline="", encoding="utf-8") as tf:
        mw, tw = csv.DictWriter(mf, fields), csv.DictWriter(tf, diag_fields)
        if not resume:
            mw.writeheader(); tw.writeheader()
            mf.flush(); tf.flush()
            # Bezpieczny punkt startowy, także gdy awaria nastąpi przed pierwszą walidacją.
            atomic_save(checkpoint(0), run_dir / "last.pt")
        try:
            while steps is None or step < steps:
                if es_state['stopped'] or (gate and step >= gate.state['end_step']):
                    break
                step += 1
                model.train()
                step_started = time.perf_counter()
                progress("generating_batch", step)
                batch = to_torch(make_batch(splits, "train", bs, task_cfg, rng), device)
                opt.zero_grad(set_to_none=True)
                loss = backward_batch(model, batch, microbatch,
                                      (lambda phase, done, total: progress(phase, step, done, total)) if show_progress else None)
                progress("optimizer", step)
                grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), clip if clip > 0 else float("inf"),
                                                           error_if_nonfinite=True))
                opt.step()
                if not all(torch.isfinite(p).all() for p in model.parameters()):
                    raise FloatingPointError("Niefinitywne parametry po aktualizacji")
                if sched:
                    sched.step()
                if step % log_every == 0:
                    mw.writerow({"step": step, "split": "train_batch", "loss": loss})
                    mf.flush()
                if step % eval_every == 0 or step == steps or step == stop_after:
                    progress("validation", step)
                    last_eval = {"val": evaluate(model, val_sets["val"], chunk)}
                    v = last_eval["val"]
                    mw.writerow({"step": step, "split": "val", "loss": v["loss"], "exact": v["exact"],
                                 "n_steps": v["n_steps"], **{f"bit{i}": x for i, x in enumerate(v["bit_acc"])}})
                    telemetry = diagnose(model, diag)
                    if not all(math.isfinite(v) for v in telemetry.values()):
                        raise FloatingPointError("Niefinitywna telemetria")
                    tw.writerow({"step": step, "grad_norm": grad_norm, "seconds": elapsed + time.perf_counter() - t0,
                                 **{f"lr/{g['group_name']}": g["lr"] for g in opt.param_groups}, **telemetry})
                    mf.flush(); tf.flush()
                    improved = v["exact"] > best_val
                    if es:
                        # Ocena wymuszona przez stop_after poza siatką nie zmienia decyzji.
                        scheduled_eval = step % eval_every == 0 or step == steps
                        score = -v["loss"] if monitor == "val_loss" else v["exact"]
                        improved = scheduled_eval and (es_state["best_score"] is None
                                                       or score > es_state["best_score"] + es_delta)
                        if improved:
                            es_state.update(best_score=score, bad_evals=0)
                        elif scheduled_eval:
                            es_state["bad_evals"] += 1
                        es_state["stopped"] = es_state["bad_evals"] >= es_patience
                    if improved:
                        best_val, best_step, best_metrics = v["exact"], step, copy.deepcopy(last_eval)
                    # Redukcja dotyczy następnej aktualizacji; telemetria powyżej opisuje wykonany krok.
                    if gate and step % eval_every == 0 and gate.observe(step, v['exact']):
                        for group in opt.param_groups:
                            group['lr'] *= gate.policy['factor']
                        print(f"  redukcja LR w kroku {step}; powód: {gate.state.get('trigger_reason', 'validation')}; "
                              f"stabilizacja do {gate.state['end_step']}", flush=True)
                    payload = checkpoint(step)
                    if improved:
                        atomic_save(payload, run_dir / "best.pt")
                    progress("checkpoint", step)
                    atomic_save(payload, run_dir / "last.pt")
                    print(f"  {step:6d} train={loss:.4f} val={v['exact']:.4f} loss={v['loss']:.4f} "
                          f"grad={grad_norm:.3g} gain={telemetry.get('gain', '-')}", flush=True)
                elif step % checkpoint_every == 0:
                    progress("checkpoint", step)
                    atomic_save(checkpoint(step), run_dir / "last.pt")
                progress("step_complete", step)
                if show_progress:
                    print(f"  postęp {step}{step_suffix}: loss={loss:.5f}, czas={time.perf_counter()-step_started:.2f} s", flush=True)
                if es and es_state["stopped"]:
                    print(f"  early stopping w kroku {step}: {monitor}; najlepszy punkt: {best_step}", flush=True)
                    break
                if step == stop_after and (steps is None or step < steps):
                    return {"status": "interrupted", "step": step, "run_dir": str(run_dir)}
        except (FloatingPointError, RuntimeError) as exc:
            progress("failed", step)
            write_json(run_dir / "failure.json", {"step": step, "error": str(exc), "last_valid_checkpoint": "last.pt"})
            raise
    # Wybór checkpointu jest już zamknięty. Testy są opcjonalne i nigdy nie trafiają do pętli treningu.
    if tcfg["evaluate_tests"]:
        sets = make_eval_sets(splits, task_cfg, n_eval, "cpu", tcfg["eval_protocol"])
        last_eval = {s: evaluate(model, d, chunk) for s, d in sets.items()}
        best_model = model_from_checkpoint(load_checkpoint(run_dir / "best.pt"), run_dir / "best.pt", device)
        best_metrics = {s: evaluate(best_model, d, chunk) for s, d in sets.items()}
    result = {"status": "complete", "name": cfg["name"], "seed": seed, "n_params": count_params(model), "steps": step,
              "seconds": round(elapsed + time.perf_counter() - t0, 3), "ln2": LN2, "source_sha256": code_hash,
              "eval_protocol": tcfg["eval_protocol"],
              "eval_episodes": n_eval, "task": cfg.get("task", {}), "graph_sha256": graph_artifact["sha256"] if graph_artifact else None,
              "final_gain": float(model.gain.detach()) if hasattr(model, "gain") else None, "final": last_eval,
              "best": best_metrics, "best_val_exact": best_val, "best_step": best_step}
    result.update(steps_max=steps, early_stopped=bool(es and es_state["stopped"]),
                  monitor=monitor, at_best=best_metrics)
    if ck and "lineage" in ck:
        result["lineage"] = ck["lineage"]
    if gate:
        result['validation_gate'] = gate.result(step)
    write_json(run_dir / "results.json", result)
    progress("complete", step)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--config")
    group.add_argument("--resume", help="katalog przebiegu z last.pt")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    if args.resume:
        if args.set:
            ap.error("Wznowienie nie pozwala zmieniać konfiguracji")
        directory = Path(args.resume).resolve()
        # Porównanie konfiguracji zachowuje oryginalny zapis ścieżki, gdy uruchamiamy z tego samego cwd.
        original = load_config(directory / "config.yaml")
        if (Path(original.get("out_dir", "runs")) / original["name"] / f"seed{original.get('seed', 0)}").resolve() != directory:
            ap.error("Do wznowienia zachowaj oryginalny katalog out_dir; przenoszenie obsługuje ewaluacja")
        run(original, resume=True)
    else:
        run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
