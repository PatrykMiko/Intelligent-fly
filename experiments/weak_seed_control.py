"""Pięć słabych ziaren: brakujące kontynuacje LR 0,003 i porównanie z zapisanym LR 0,0003.

python -m experiments.weak_seed_control --device cuda
Wyłącznie diagnostyka treningu i walidacji; bez kolejnej pełnej serii i testów końcowych.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from experiments.preconnectome import ensure_run
from experiments.random_baseline import drawdown, read_json, save_json
from task import Splits, TaskConfig
from train.branching import branch_config, file_hash, inspect_parent, prepare_branch
from train.checkpoints import load_checkpoint, load_model, model_from_checkpoint
from train.evaluation import evaluate, exhaustive_sets
from train.train import load_config, source_fingerprint

CASES = (("graph1", 1), ("graph1", 2), ("split2", 0), ("split2", 2), ("split2", 3))
MIN_PARENT_STEPS = 20000
EXTRA_STEPS = 5000


def inspect_pair(source, suffix, seed):
    parent = source / f"warmup_{suffix}" / f"seed{seed}"
    reference = source / f"confirm_{suffix}" / f"seed{seed}"
    ck, info = inspect_parent(parent)
    cfg = load_config(reference / "config.yaml")
    expected, _ = branch_config(parent, cfg["out_dir"], cfg["name"], EXTRA_STEPS, 0.1, cfg["device"])
    result = read_json(reference / "results.json")
    lineage = read_json(reference / "parent.json")
    if (ck["step"] < MIN_PARENT_STEPS or ck["cfg"]["seed"] != seed or cfg != expected
            or result["status"] != "complete" or result["steps"] != cfg["train"]["steps"]
            or lineage["parent"] != info or lineage["lr_scale"] != 0.1
            or result.get("lineage") != lineage or lineage["config"] != cfg
            or result["source_sha256"] != lineage["source_sha256"]):
        raise ValueError(f"Nieporównywalny rodzic lub wynik LR 0,0003: {reference}")
    for filename, step in (("last.pt", result["steps"]), ("best.pt", result["best_step"])):
        saved = load_checkpoint(reference / filename)
        if (saved["step"] != step or saved["cfg"] != cfg or saved.get("lineage") != lineage
                or saved["source_sha256"] != result["source_sha256"]):
            raise ValueError(f"Niezgodny checkpoint odniesienia: {reference / filename}")
        model_from_checkpoint(saved, reference / filename)
    if (reference / "failure.json").exists():
        raise ValueError(f"Wynik odniesienia ma zapisaną awarię: {reference}")
    return {"case": f"{suffix}_seed{seed}", "suffix": suffix, "seed": seed, "parent": info,
            "reference": str(reference), "reference_files": {
                f: file_hash(reference / f) for f in ("config.yaml", "results.json", "parent.json",
                    "last.pt", "best.pt", "graph.npz", "metrics.csv", "telemetry.csv")}}


def learning_summary(directory, start):
    r = read_json(directory / "results.json")
    cfg = load_config(directory / "config.yaml")
    with (directory / "metrics.csv").open(newline="") as f:
        rows = [v for v in csv.DictReader(f) if v["split"] == "val"]
    steps = [int(v["step"]) for v in rows]
    interval, end = cfg["train"]["eval_every"], cfg["train"]["steps"]
    expected = sorted({start, end} | set(range((start // interval + 1) * interval, end + 1, interval)))
    values = [float(v["exact"]) for v in rows]
    if (steps != expected or not all(math.isfinite(v) and 0 <= v <= 1 for v in values)
            or r["status"] != "complete" or r["steps"] != end
            or abs(max(values) - r["best"]["val"]["exact"]) > 1e-9
            or abs(values[-1] - r["final"]["val"]["exact"]) > 1e-9):
        raise ValueError(f"Niekompletna lub niezgodna walidacja: {directory}")
    with (directory / "telemetry.csv").open(newline="") as f:
        telemetry = list(csv.DictReader(f))
    if ([int(v["step"]) for v in telemetry] != expected
            or not all(math.isfinite(float(v)) for row in telemetry for v in row.values() if v)):
        raise ValueError(f"Niekompletna lub niefinitywna telemetria: {directory}")
    return {"initial": values[0], "best": max(values), "last": values[-1], "best_step": r["best_step"],
            "drawdown": drawdown(values), "best_last_gap": max(values) - values[-1],
            "recorded_failure": (directory / "failure.json").exists(), "seconds": r["seconds"]}


def diagnostics(directory, cache, device):
    identity = {"checkpoint_hashes": {f: file_hash(directory / f) for f in ("best.pt", "last.pt")},
                "graph_file_sha256": file_hash(directory / "graph.npz"),
                "evaluator_source_sha256": source_fingerprint(), "device": device,
                "protocol": "uniform_triples_v1", "splits": ["train", "val"]}
    if cache.exists():
        saved = read_json(cache)
        if saved["identity"] != identity:
            raise ValueError(f"Nieaktualna diagnostyka: {cache}")
        return saved["metrics"]
    results = {}
    for checkpoint in ("best.pt", "last.pt"):
        model, ck = load_model(directory / checkpoint, device)
        cfg = TaskConfig(**ck["cfg"]["task"])
        data = exhaustive_sets(Splits(cfg), cfg, model, selected=("train", "val"))
        results[checkpoint] = {s: evaluate(model, d, chunk=128) for s, d in data.items()}
    cache.parent.mkdir(exist_ok=True)
    save_json(cache, {"identity": identity, "metrics": results})
    return results


def write_report(root, rows, expected_count):
    complete = len(rows) == expected_count
    result = {"status": "diagnostic_complete" if complete else "in_progress",
              "completed": len(rows), "expected": expected_count, "rows": rows,
              "scope": "selected_weak_seeds_training_and_validation_only",
              "connectome_ready": False}
    save_json(root / "diagnostics.json", result)
    lines = ["# Kontrola LR dla słabych ziaren", "", f"Status: **{result['status']}**; {len(rows)}/{expected_count} przypadków.", "",
             "LR 0,003 jest nową kontynuacją tego samego rodzica co zapisane LR 0,0003. Porównanie dotyczy wybranych słabych ziaren.", "",
             "| Przypadek | Val start | Best 0,003 | Best 0,0003 | Różnica best [pp] | Last 0,003 | Last 0,0003 | Spadek 0,003 | Spadek 0,0003 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        h, l = row["high_lr"], row["low_lr"]
        lines.append(f"| {row['case']} | {h['initial']:.3f} | {h['best']:.3f} | {l['best']:.3f} | "
                     f"{100*(h['best']-l['best']):+.1f} | {h['last']:.3f} | {l['last']:.3f} | "
                     f"{h['drawdown']:.3f} | {l['drawdown']:.3f} |")
    lines += ["", "## Pełna enumeracja na końcu kontynuacji", "",
              "| Przypadek | LR | Trening exact | Walidacja exact | Bit 5 trening | Bit 5 walidacja |",
              "|---|---|---|---|---|---|"]
    for row in rows:
        for key, label in (("high_diagnostics", "0,003"), ("low_diagnostics", "0,0003")):
            d = row[key]["last.pt"]
            lines.append(f"| {row['case']} | {label} | {d['train']['exact']:.3f} | {d['val']['exact']:.3f} | "
                         f"{d['train']['bit_acc'][5]:.3f} | {d['val']['bit_acc'][5]:.3f} |")
    lines += ["", "## Interpretacja", "",
              "Porównaj równocześnie jakość treningu, walidację i załamania. Poprawa przy większym LR wspiera hipotezę zbyt wczesnej redukcji; "
              "brak poprawy uzasadnia diagnostykę reprezentacji i uczenia najstarszego bitu.",
              "To badanie diagnostyczne wybranych przypadków, nie nowa ocena ogólnej skuteczności ani zgoda na przejście do connectome.",
              "Nie uruchamiano testów końcowych. Best wybierano na walidacji w zakresie punktu rodzicielskiego i nowej fazy. "
              "Pełna enumeracja waży trójki równomiernie, więc różni się od walidacji epizodowej używanej w treningu.",
              "Szczegóły obu checkpointów (best/last), sześciu bitów i strat znajdują się w diagnostics.json. "
              "Oryginalne wyniki niższego LR pozostają niezmienione."]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Raport: {root / 'report.md'} ({result['status']})", flush=True)
    return result


def execute(source, root, pairs, device):
    rows = []
    for pair in pairs:
        if inspect_pair(source, pair["suffix"], pair["seed"]) != pair:
            raise ValueError("Pliki źródłowe zmieniły się po zamknięciu protokołu")
        parent = Path(pair["parent"]["directory"])
        cfg, _ = branch_config(parent, root, f"control_{pair['suffix']}", EXTRA_STEPS, 1.0, device)
        directory = prepare_branch(parent, cfg, expected_parent=pair["parent"])
        ensure_run(cfg)
        reference = Path(pair["reference"])
        high = learning_summary(directory, pair["parent"]["step"])
        low = learning_summary(reference, pair["parent"]["step"])
        if abs(high["initial"] - low["initial"]) > 1e-9:
            raise ValueError("Gałęzie mają różne wyniki początkowe")
        rows.append({"case": pair["case"], "high_lr": high, "low_lr": low,
                     "high_diagnostics": diagnostics(directory, root / "evaluations" / f"{pair['case']}_high.json", device),
                     "low_diagnostics": diagnostics(reference, root / "evaluations" / f"{pair['case']}_low.json", device)})
        write_report(root, rows, len(pairs))
    return read_json(root / "diagnostics.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=Path("runs/late_stabilization"))
    ap.add_argument("--root", type=Path, default=Path("runs/weak_seed_control"))
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if not args.dry_run:
        if device == "cpu" and args.device != "cpu":
            ap.error("Brak CUDA; CPU wymaga jawnego --device cpu")
        if device == "cuda" and not torch.cuda.is_available():
            ap.error("PyTorch nie widzi CUDA")
    source, root = args.source.resolve(), args.root.resolve()
    if source == root or source in root.parents or root in source.parents:
        ap.error("Wyniki muszą mieć katalog oddzielny od źródła")
    pairs = [inspect_pair(source, suffix, seed) for suffix, seed in CASES]
    manifest = {"version": 1, "cases": pairs, "source": str(source), "root": str(root), "device": device,
                "extra_steps": EXTRA_STEPS, "minimum_parent_steps": MIN_PARENT_STEPS,
                "source_sha256": source_fingerprint(), "eval_splits": ["train", "val"]}
    if args.dry_run:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        print("Pięć nowych kontynuacji po 5000 kroków; zapisane niskie LR tylko do odczytu; brak pełnej serii i testów.")
        return
    if root.exists() and any(root.iterdir()) and not (root / "suite.json").exists():
        ap.error("Niepusty katalog bez manifestu; wybierz nowy --root")
    root.mkdir(parents=True, exist_ok=True)
    save_json(root / "suite.json", manifest, frozen=True)
    execute(source, root, pairs, device)


if __name__ == "__main__":
    main()
