"""Ocena zamkniętych eksperymentów: best.pt, pełna tabela i opcjonalne sprzężenie nóg.

python -m scripts.eval_checkpoints 'runs/rate*/seed*' --episodes 2048 --exhaustive --rollout --save
Nowe checkpointy używają swojego protokołu; historyczne zachowują legacy_v1.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import statistics

SPLITS = ("val", "test_pairs", "test_x", "test_states")


def eval_run(run_dir, ckpt="best.pt", episodes=None, device=None, *, exhaustive=False, closed_loop=False,
             protocol=None, save=False, chunk=64, detailed=False):
    import torch
    from task import Splits, TaskConfig
    from train.checkpoints import load_model
    from train.evaluation import evaluate, make_eval_sets, exhaustive_sets, rollout
    from train.train import write_json

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(run_dir) / ckpt
    model, ck = load_model(path, device)
    cfg = ck["cfg"]
    task_cfg = TaskConfig(**cfg.get("task", {}))
    splits = Splits(task_cfg)
    n = int(cfg["train"].get("eval_episodes", 512)) if episodes is None else episodes
    selected_protocol = protocol or cfg["train"].get("eval_protocol", "legacy_v1")
    sets = make_eval_sets(splits, task_cfg, n, "cpu", selected_protocol)
    metrics = {s: evaluate(model, sets[s], chunk) for s in SPLITS}
    report = {"checkpoint": ckpt, "step": ck.get("step"), "eval_protocol": selected_protocol,
              "eval_episodes": n, "task": cfg.get("task", {}), "name": cfg["name"], "seed": cfg.get("seed", 0),
              "graph_sha256": ck.get("graph_artifact", {}).get("sha256"), "source_sha256": ck.get("source_sha256"),
              "gain": float(model.gain.detach()) if hasattr(model, "gain") else None, "metrics": metrics}
    if exhaustive:
        tables = exhaustive_sets(splits, task_cfg, model)
        report["exhaustive"] = {s: evaluate(model, d, chunk) for s, d in tables.items()}
        report["exhaustive_protocol"] = "uniform_triples_v1"
    if closed_loop:
        if task_cfg.legs_mode != "teacher":
            raise ValueError("Rollout ze sprzężeniem nóg wymaga modelu trenowanego w teacher")
        report["rollout"] = {s: rollout(model, d, chunk) for s, d in sets.items()}
    if save:
        write_json(Path(run_dir) / f"{Path(ckpt).stem}_evaluation.json", report)
    if detailed:
        return report
    return {s: metrics[s]["exact"] for s in SPLITS} | {"step": report["step"], "gain": report["gain"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--device", choices=["cpu", "cuda"])
    ap.add_argument("--protocol", choices=["legacy_v1", "independent_v2"])
    ap.add_argument("--exhaustive", action="store_true")
    ap.add_argument("--rollout", action="store_true")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    dirs = sorted(d for d in glob.glob(a.runs) if Path(d).is_dir())
    if not dirs:
        raise SystemExit("brak katalogów")
    rows = []
    signatures = set()
    print("| przebieg | krok | " + " | ".join(SPLITS) + " | gain |\n|---|---|" + "---|" * (len(SPLITS) + 1))
    for d in dirs:
        report = eval_run(d, a.ckpt, a.episodes, a.device, exhaustive=a.exhaustive, closed_loop=a.rollout,
                          protocol=a.protocol, save=a.save, chunk=a.chunk, detailed=True)
        signatures.add(json.dumps([report["eval_protocol"], report["eval_episodes"], report["task"]], sort_keys=True))
        r = {s: report["metrics"][s]["exact"] for s in SPLITS}
        rows.append(r)
        g = "-" if report["gain"] is None else f"{report['gain']:.2f}"
        print(f"| {d} | {report['step']} | " + " | ".join(f"{r[s]:.3f}" for s in SPLITS) + f" | {g} |", flush=True)
    if len(rows) > 1:
        if len(signatures) != 1:
            raise SystemExit("Nie agreguję różnych protokołów, liczby epizodów ani ustawień zadania")
        ms = [f"{statistics.fmean(r[s] for r in rows):.3f} ± {statistics.stdev(r[s] for r in rows):.3f}" for s in SPLITS]
        print(f"| **średnia ± sd ({len(rows)} ziaren)** | | " + " | ".join(ms) + " | |")


if __name__ == "__main__":
    main()
