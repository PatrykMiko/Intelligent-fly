"""Dwie kontynuacje Rate 20k, a po wyborze potwierdzenia przed connectome.

python -m experiments.late_stabilization --device cuda
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from experiments import random_baseline as baseline
from experiments.preconnectome import SEEDS, configuration, digest, ensure_run
from train.branching import branch_config, inspect_parent, prepare_branch
from train.train import source_fingerprint

VARIANTS = {"continue_lr003": 1.0, "continue_lr0003": 0.1}
MIN_PARENT_STEPS = 20000
MIN_EXTRA_STEPS = 5000


def parent_set(directory):
    parents, configs = [], []
    for seed in SEEDS:
        ck, info = inspect_parent(directory / f"seed{seed}")
        if ck["cfg"]["seed"] != seed:
            raise ValueError("Numery ziaren rodzicielskich są niezgodne")
        cfg = copy.deepcopy(ck["cfg"])
        cfg.pop("seed")
        configs.append(cfg)
        parents.append(info)
    if any(c != configs[0] for c in configs[1:]):
        raise ValueError("Rodzice różnią się konfiguracją poza seed")
    if len({p["threads"] for p in parents}) != 1:
        raise ValueError("Rodzice mają różną liczbę wątków")
    return parents


def continue_group(root, parent_dir, name, scale, extra_steps, device, frozen_parents=None):
    starts = []
    for seed in SEEDS:
        parent = parent_dir / f"seed{seed}"
        cfg, info = branch_config(parent, root, name, extra_steps, scale, device)
        prepare_branch(parent, cfg, expected_parent=frozen_parents[seed] if frozen_parents else None)
        ensure_run(cfg)
        starts.append(info["step"])
    if len(set(starts)) != 1:
        raise ValueError("Rodzice muszą mieć ten sam budżet")
    cfg = configuration(cfg, name, 0)
    result = baseline.assess(root, cfg, start_step=starts[0])
    result["checks"]["full_continuation_budget"] = starts[0] >= MIN_PARENT_STEPS and extra_steps >= MIN_EXTRA_STEPS
    result["passed"] = all(result["checks"].values())
    result["start_step"] = starts[0]
    result["extra_steps"] = extra_steps
    result["initial_validation"] = baseline.describe([
        baseline.read_json(root / name / f"seed{s}/parent.json")["parent"]["validation"] for s in SEEDS])
    return cfg, result


def make_selection(root, summaries):
    eligible = [name for name, row in summaries.items() if row["passed"]]
    selected = max(eligible, key=lambda n: summaries[n]["validation"]["mean"]) if eligible else None
    result = {"selected": selected, "variants": summaries, "policy": baseline.POLICY,
              "criterion": "validation_quality_and_continuation_stability_then_highest_validation_mean",
              "validation_fingerprint": digest(summaries)}
    baseline.save_json(root / "selection.json", result, frozen=True)
    return result


def report(root, selection, confirmations=None, evaluations=None):
    result = baseline.write_report(root, selection, confirmations, evaluations)
    result["protocol"] = "late_stabilization_v1"
    result["note"] = "Best obejmuje parent last i kontynuację; nie dziedziczy historycznego best przed rozwidleniem."
    baseline.save_json(root / "readiness.json", result)
    path = root / "report.md"
    text = path.read_text()
    text = text.replace("# Punkt odniesienia na grafie losowym", "# Późna stabilizacja na grafie losowym")
    text = text.replace("Największy spadek w końcowych 20%", "Największy spadek w ocenianym oknie")
    text += ("\n## Kontynuacje\n\nObie gałęzie każdego ziarna zaczynają od identycznego last.pt rodzica, "
             "wraz ze stanem AdamW i RNG. Best obejmuje punkt startowy oraz nową fazę; nie korzysta ze starszego best rodzica. "
             "Stabilność Rate oceniamy w całej kontynuacji, z punktem rodzicielskim. "
             "Przy domyślnych 20k + 5k jest to ostatnie 20% łącznego budżetu. "
             "Czas gałęzi nie obejmuje uczenia rodzica.\n\n")
    for name, row in selection["variants"].items():
        text += f"- `{name}`: start {row['start_step']}, dodatkowe {row['extra_steps']} kroków; "
        text += f"walidacja startowa średnio {row['initial_validation']['mean']:.3f}.\n"
    if result["status"] == "awaiting_confirmation":
        text += "\nPotwierdzenia: `python -m experiments.late_stabilization --device cuda --stage all`.\n"
    path.write_text(text, encoding="utf-8")
    return result


def execute(root, parent_dir, parents, extra_steps, device, episodes, stage="all"):
    configs, summaries = {}, {}
    for name, scale in VARIANTS.items():
        configs[name], summaries[name] = continue_group(root, parent_dir, name, scale, extra_steps, device, parents)
    selection = make_selection(root, summaries)
    result = report(root, selection)
    chosen = selection["selected"]
    if chosen is None or stage == "train":
        return result

    parent_ck, _ = inspect_parent(parent_dir / "seed0")
    warmup_base = copy.deepcopy(parent_ck["cfg"])
    warmup_base.update(out_dir=str(root), device=device)
    warmup_base["train"]["num_threads"] = parents[0]["threads"]
    confirmations = {}
    for suffix in ("graph1", "split2"):
        warmup = copy.deepcopy(warmup_base)
        warmup["name"] = f"warmup_{suffix}"
        if suffix == "graph1":
            warmup["model"]["graph"]["seed"] = 1
        else:
            warmup["task"]["split_seed"] = 2
        for seed in SEEDS:
            ensure_run(configuration(warmup, warmup["name"], seed))
        name = f"confirm_{suffix}"
        configs[name], confirmations[name] = continue_group(root, root / warmup["name"], name,
                                                            VARIANTS[chosen], extra_steps, device)
    gru = copy.deepcopy(warmup_base)
    gru["name"], gru["model"] = "gru_binary_reference", {"name": "gru", "hidden": 60}
    gru["train"].update(steps=warmup_base["train"]["steps"] + extra_steps,
                         lr_schedule="cosine", weight_decay=0.0, microbatch_size=64)
    confirmations[gru["name"]] = baseline.train_group(root, gru)
    configs[gru["name"]] = gru
    evaluations = {n: baseline.evaluate_group(root, configs[n], episodes) for n in [chosen, *confirmations]}
    return report(root, selection, confirmations, evaluations)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parents", type=Path, default=Path("runs/random_baseline/rate_binary20k"))
    ap.add_argument("--root", type=Path, default=Path("runs/late_stabilization"))
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--stage", choices=["train", "all"], default="all")
    ap.add_argument("--extra-steps", type=int, default=5000)
    ap.add_argument("--test-episodes", type=int, default=2048)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if min(args.extra_steps, args.test_episodes) < 1:
        ap.error("Budżet i liczba epizodów muszą być dodatnie")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if not args.dry_run:
        if device == "cpu" and args.device != "cpu":
            ap.error("Brak CUDA. Użyj laptopa z GPU; CPU wymaga jawnego --device cpu.")
        if device == "cuda" and not torch.cuda.is_available():
            ap.error("PyTorch nie widzi CUDA")
    root, parent_dir = args.root.resolve(), args.parents.resolve()
    if root == parent_dir or root in parent_dir.parents or parent_dir in root.parents:
        ap.error("Nowa seria musi mieć katalog oddzielny od rodziców")
    parents = parent_set(parent_dir)
    manifest = {"version": 1, "parents": parents, "root": str(root), "device": device,
                "extra_steps": args.extra_steps, "test_episodes": args.test_episodes,
                "variants": VARIANTS, "policy": baseline.POLICY,
                "minimum_parent_steps": MIN_PARENT_STEPS, "minimum_extra_steps": MIN_EXTRA_STEPS,
                "source_sha256": source_fingerprint(), "confirmation_graph_seed": 1, "confirmation_split_seed": 2}
    if args.dry_run:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        print("10 kontynuacji po 5k przy ustawieniach domyślnych; potem warunkowo 10 Rate od zera 20k+5k i 5 GRU 25k.")
        return
    if root.exists() and any(root.iterdir()) and not (root / "suite.json").exists():
        ap.error("Niepusty katalog bez manifestu; wybierz nowy --root")
    root.mkdir(parents=True, exist_ok=True)
    baseline.save_json(root / "suite.json", manifest, frozen=True)
    execute(root, parent_dir, parents, args.extra_steps, device, args.test_episodes, args.stage)


if __name__ == "__main__":
    main()
