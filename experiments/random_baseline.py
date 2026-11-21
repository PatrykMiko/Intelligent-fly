"""Binary na grafie losowym: budżet, warunkowa ablacja dynamiki i niezależne potwierdzenie.

python -m experiments.random_baseline --device cuda
Ta sama komenda wznawia przerwane biegi i pomija ukończone. Nie importuje connectome.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch

from experiments.preconnectome import ROOT, SEEDS, configuration, digest, ensure_run
from scripts.eval_checkpoints import eval_run
from train.train import load_config, source_fingerprint

BASELINE = "rate_binary20k"
SLOW = "rate_binary20k_slow_dynamics"
POLICY = {
    "minimum_steps": 20000,
    "mean_min": 0.75,
    "worst_min": 0.50,
    "sd_max": 0.15,
    "tail_fraction": 0.20,
    "tail_drawdown_max": 0.20,
    "best_last_gap_max": 0.10,
}
SPLITS = ("test_pairs", "test_x", "test_states")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value, *, frozen=False):
    if path.exists() and frozen:
        if read_json(path) != value:
            raise ValueError(f"Zamknięty protokół lub wyniki zmieniły się: {path}; użyj nowego --root")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def describe(values):
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Brak wyników lub niefinitywne wyniki")
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "seeds": values}


def quality(summary):
    return (summary["mean"] >= POLICY["mean_min"] and summary["min"] >= POLICY["worst_min"]
            and summary["sd"] <= POLICY["sd_max"])


def drawdown(values):
    peak, worst = values[0], 0.0
    for value in values:
        peak = max(peak, value)
        worst = max(worst, peak - value)
    return worst


def assess(root, cfg, *, start_step=0):
    """Decyzja wyłącznie z walidacji i telemetrii; nigdy z best_evaluation.json."""
    records, diagnostics, graphs = [], [], []
    steps = cfg["train"]["steps"]
    for seed in SEEDS:
        directory = root / cfg["name"] / f"seed{seed}"
        expected = configuration(cfg, cfg["name"], seed)
        if load_config(directory / "config.yaml") != expected:
            raise ValueError(f"Inna konfiguracja: {directory}")
        r = read_json(directory / "results.json")
        if (r["status"] != "complete" or r["steps"] != steps or r["seed"] != seed
                or r["source_sha256"] != source_fingerprint()):
            raise ValueError(f"Niekompletny lub niezgodny wynik: {directory}")
        with (directory / "metrics.csv").open(newline="") as f:
            vals = [x for x in csv.DictReader(f) if x["split"] == "val"]
        interval = cfg["train"]["eval_every"]
        expected_steps = sorted(set(range((start_step // interval + 1) * interval, steps + 1, interval)) | {steps}
                                | ({start_step} if start_step else set()))
        if [int(x["step"]) for x in vals] != expected_steps:
            raise ValueError(f"Niekompletna siatka walidacji: {directory}")
        values = [float(x["exact"]) for x in vals]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
            raise ValueError(f"Niepoprawna walidacja: {directory}")
        if (abs(max(values) - r["best"]["val"]["exact"]) > 1e-9
                or abs(values[-1] - r["final"]["val"]["exact"]) > 1e-9):
            raise ValueError(f"CSV i results.json różnią się: {directory}")
        with (directory / "telemetry.csv").open(newline="") as f:
            telemetry = list(csv.DictReader(f))
        finite = (bool(telemetry) and [int(x["step"]) for x in telemetry] == expected_steps
                  and all(math.isfinite(float(v)) for row in telemetry for v in row.values() if v))
        tail_start = start_step if start_step else steps * (1 - POLICY["tail_fraction"])
        tail = [float(x["exact"]) for x in vals if int(x["step"]) >= tail_start]
        midpoint = next((float(x["exact"]) for x in vals if int(x["step"]) == steps // 2), None)
        diagnostics.append({"seed": seed, "best_step": r["best_step"], "val_half_budget": midpoint,
                            "val_final": values[-1], "best_last_gap": max(values) - values[-1],
                            "tail_drawdown": drawdown(tail), "full_drawdown": drawdown(values),
                            "telemetry_finite": finite, "recorded_failure": (directory / "failure.json").exists()})
        if cfg["model"]["name"] == "rate":
            g = read_json(directory / "graph_report.json")
            graphs.append(g["all_legs_receive_both_inputs"] and g["sha256"] == r["graph_sha256"])
        records.append(r)
    best = describe([r["best"]["val"]["exact"] for r in records])
    checks = {
        "full_budget": steps >= POLICY["minimum_steps"],
        "validation_quality": quality(best),
        "tail_stable": all(d["tail_drawdown"] <= POLICY["tail_drawdown_max"] for d in diagnostics),
        "best_last_close": all(d["best_last_gap"] <= POLICY["best_last_gap_max"] for d in diagnostics),
        "finite_telemetry": all(d["telemetry_finite"] for d in diagnostics),
        "no_recorded_failures": not any(d["recorded_failure"] for d in diagnostics),
        "reachable_outputs": all(graphs),
    }
    return {"validation": best, "final_validation": describe([d["val_final"] for d in diagnostics]),
            "diagnostics": diagnostics, "checks": checks, "passed": all(checks.values()),
            "training_seconds": sum(r["seconds"] for r in records)}


def slow_needed(summary):
    return not (summary["checks"]["tail_stable"] and summary["checks"]["best_last_close"])


def candidate(base, name):
    cfg = configuration(base, name, 0)
    if name == SLOW:
        cfg["train"].update(gain_lr_scale=0.1, dynamics_lr_scale=0.1)
    return cfg


def train_group(root, cfg):
    for seed in SEEDS:
        ensure_run(configuration(cfg, cfg["name"], seed))
    return assess(root, cfg)


def select(root, base):
    summaries = {BASELINE: assess(root, candidate(base, BASELINE))}
    use_slow = slow_needed(summaries[BASELINE])
    if use_slow:
        summaries[SLOW] = assess(root, candidate(base, SLOW))
    eligible = [name for name, row in summaries.items() if row["passed"]]
    chosen = max(eligible, key=lambda name: summaries[name]["validation"]["mean"]) if eligible else None
    result = {"selected": chosen, "slow_dynamics_required": use_slow, "variants": summaries,
              "criterion": "validation_quality_and_late_stability_then_highest_validation_mean",
              "policy": POLICY, "validation_fingerprint": digest(summaries)}
    save_json(root / "selection.json", result, frozen=True)
    return result


def confirmation_configs(base, chosen):
    selected = candidate(base, chosen)
    graph = copy.deepcopy(selected)
    graph["name"], graph["model"]["graph"]["seed"] = "rate_binary_graph1", 1
    split = copy.deepcopy(selected)
    split["name"], split["task"]["split_seed"] = "rate_binary_split2", 2
    gru = copy.deepcopy(base)
    gru["name"], gru["model"] = "gru_binary_reference", {"name": "gru", "hidden": 60}
    gru["train"].update(lr_schedule="cosine", weight_decay=0.0, microbatch_size=64)
    return [graph, split, gru]


def evaluate_group(root, cfg, episodes):
    evaluations = []
    for seed in SEEDS:
        directory = root / cfg["name"] / f"seed{seed}"
        r = read_json(directory / "results.json")
        expected = {"checkpoint": "best.pt", "step": r["best_step"], "task": r["task"],
                    "eval_episodes": episodes, "eval_protocol": r["eval_protocol"],
                    "source_sha256": r["source_sha256"], "graph_sha256": r["graph_sha256"],
                    "seed": seed, "name": cfg["name"],
                    "checkpoint_sha256": hashlib.sha256((directory / "best.pt").read_bytes()).hexdigest()}
        path = directory / "best_evaluation.json"
        if path.exists():
            e = read_json(path)
            if any(e.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Nieaktualna ewaluacja: {path}")
        else:
            e = eval_run(directory, episodes=episodes, device=cfg["device"],
                         exhaustive=cfg["model"]["name"] == "rate", closed_loop=True,
                         chunk=cfg["train"]["eval_chunk"], detailed=True)
            e["checkpoint_sha256"] = expected["checkpoint_sha256"]
            save_json(path, e)
        for split in SPLITS:
            if split not in e.get("metrics", {}) or split not in e.get("rollout", {}):
                raise ValueError(f"Niepełna ewaluacja: {path}")
            if cfg["model"]["name"] == "rate" and split not in e.get("exhaustive", {}):
                raise ValueError(f"Brak enumeracji trójek: {path}")
        evaluations.append(e)
    return {"tests": {s: describe([e["metrics"][s]["exact"] for e in evaluations]) for s in SPLITS},
            "exhaustive": {s: describe([e["exhaustive"][s]["exact"] for e in evaluations]) for s in SPLITS}
            if cfg["model"]["name"] == "rate" else None,
            "rollout": {k: describe([e["rollout"]["test_pairs"][k] for e in evaluations])
                        for k in ("episode_exact", "final_state_exact", "mean_correct_prefix")}}


def write_report(root, selection, confirmations=None, evaluations=None):
    confirmations, evaluations = confirmations or {}, evaluations or {}
    selected = selection["selected"]
    summaries = selection["variants"] | confirmations
    checks = {f"validation/{name}": row["passed"] for name, row in confirmations.items()}
    if selected:
        checks[f"validation/{selected}"] = summaries[selected]["passed"]
    for name, e in evaluations.items():
        for split, value in e["tests"].items():
            checks[f"test/{name}/{split}"] = quality(value)
    complete = bool(selected) and len(confirmations) == 3 and len(evaluations) == 4
    status = ("needs_review" if not selected else "awaiting_confirmation")
    if complete:
        status = "random_baseline_ready" if all(checks.values()) else "needs_review"
    result = {"status": status, "selected": selected, "policy": POLICY, "summaries": summaries,
              "evaluations": evaluations, "checks": checks,
              "scope": "random_graph_binary_teacher_reset; not a reliable autonomous calculator"}
    save_json(root / "readiness.json", result)
    lines = ["# Punkt odniesienia na grafie losowym", "", f"Status: **{status}**. Wybrany wariant: `{selected}`.", "",
             "Wszystkie warianty używają binary. Pięć ziaren, best.pt wybierany wyłącznie na walidacji.", "",
             "| Wariant | Val best średnia ± SD | Najsłabsze ziarno | Val last średnia | Największy spadek w końcowych 20% | Warunki walidacyjne |",
             "|---|---|---|---|---|---|"]
    for name, row in summaries.items():
        v = row["validation"]
        failed = ", ".join(k for k, ok in row["checks"].items() if not ok) or "OK"
        lines.append(f"| {name} | {v['mean']:.3f} ± {v['sd']:.3f} | {v['min']:.3f} | "
                     f"{row['final_validation']['mean']:.3f} | "
                     f"{max(d['tail_drawdown'] for d in row['diagnostics']):.3f} | {failed} |")
    lines += ["", "## Diagnostyka ziaren", "",
              "| Wariant | Seed | Val przy połowie budżetu | Val last | Krok best | Best minus last | Spadek w końcówce |",
              "|---|---|---|---|---|---|---|"]
    for name, row in summaries.items():
        for d in row["diagnostics"]:
            mid = "—" if d["val_half_budget"] is None else f"{d['val_half_budget']:.3f}"
            lines.append(f"| {name} | {d['seed']} | {mid} | {d['val_final']:.3f} | {d['best_step']} | "
                         f"{d['best_last_gap']:.3f} | {d['tail_drawdown']:.3f} |")
    if evaluations:
        lines += ["", "## Testy po zamknięciu wyboru", "",
                  "| Wariant | Pary | Nowe X | Nowe stany | Cały epizod rollout | Końcowy stan rollout |",
                  "|---|---|---|---|---|---|"]
        for name, e in evaluations.items():
            vals = [f"{e['tests'][s]['mean']:.3f} ± {e['tests'][s]['sd']:.3f}" for s in SPLITS]
            lines.append(f"| {name} | " + " | ".join(vals) +
                         f" | {e['rollout']['episode_exact']['mean']:.3f} | {e['rollout']['final_state_exact']['mean']:.3f} |")
    lines += ["", "## Dalszy krok", ""]
    if status == "needs_review":
        lines += ["Pozostajemy na grafie losowym. Przeanalizuj słabe ziarna i warunki oznaczone jako niespełnione.",
                  "Skrypt nie zwiększa sam budżetu ani nie dobiera kolejnych ustawień na testach."]
    elif status == "awaiting_confirmation":
        lines += ["Zakończono wybór na walidacji. Uruchom tę samą komendę ze --stage all, aby wykonać potwierdzenia."]
    else:
        lines += ["Ustalono punkt odniesienia dla binary na grafach losowych. Można zaplanować mały pilotaż connectome.",
                  "To bramka robocza, nie dowód biologicznej przewagi ani gotowości demonstratora."]
    lines += ["", "Spadek w końcówce to największa strata dokładności od wcześniejszego maksimum w ostatnich 20% treningu.",
              "Progi: średnia ≥ 0,75, minimum ≥ 0,50, SD ≤ 0,15; spadek w końcówce ≤ 0,20 i best–last ≤ 0,10 w każdym ziarnie.",
              "Rollout obejmuje także wypełniacze epizodów i nie jest warunkiem tej bramki. Testy nie wpływają na wybór wariantu.",
              "Szczegóły, pełna enumeracja oraz przyczyny niespełnionych warunków są w readiness.json i best_evaluation.json."]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Raport: {root / 'report.md'} — {status}", flush=True)
    return result


def execute(root, base, episodes, stage="all"):
    baseline = train_group(root, candidate(base, BASELINE))
    if slow_needed(baseline):
        print("Pozostały załamania: porównuję LR dynamiki ×0,1, bez zmiany wejścia i odczytu.", flush=True)
        train_group(root, candidate(base, SLOW))
    selection = select(root, base)
    result = write_report(root, selection)
    if stage == "train" or selection["selected"] is None:
        return result
    cfgs = confirmation_configs(base, selection["selected"])
    confirmations = {cfg["name"]: train_group(root, cfg) for cfg in cfgs}
    # Wyniki potwierdzenia nie zmieniają wyboru i nie uruchamiają kolejnego strojenia.
    evaluations = {cfg["name"]: evaluate_group(root, cfg, episodes)
                   for cfg in [candidate(base, selection["selected"])] + cfgs}
    return write_report(root, selection, confirmations, evaluations)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--root", type=Path, default=Path("runs/random_baseline"))
    ap.add_argument("--stage", choices=["all", "train"], default="all")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--test-episodes", type=int, default=2048)
    ap.add_argument("--microbatch", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true", help="Pokaż protokół bez tworzenia plików i treningów")
    args = ap.parse_args()
    if min(args.steps, args.episodes, args.test_episodes, args.microbatch) < 1:
        ap.error("Rozmiary muszą być dodatnie")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if not args.dry_run:
        if device == "cpu" and args.device != "cpu":
            ap.error("Brak CUDA. Uruchom na laptopie z GPU; CPU wymaga jawnego --device cpu.")
        if device == "cuda" and not torch.cuda.is_available():
            ap.error("Wybrano CUDA, ale PyTorch nie widzi GPU")
    root = args.root.resolve()
    base = load_config(ROOT / "experiments/configs/rate_stable.yaml")
    base.update(device=device, out_dir=str(root))
    base["task"]["screen_encoding"] = "binary"
    base["train"].update(steps=args.steps, lr=0.003, lr_schedule="constant", evaluate_tests=False,
                         eval_episodes=args.episodes, microbatch_size=args.microbatch)
    manifest = {"version": 1, "base": base, "seeds": list(SEEDS), "policy": POLICY,
                "test_episodes": args.test_episodes, "source_sha256": source_fingerprint(),
                "conditional_slow_lr_scale": 0.1, "confirmation_graph_seed": 1, "confirmation_split_seed": 2}
    if args.dry_run:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        print("5 treningów bazowych; 5 dodatkowych tylko przy niestabilności. Jeśli wybór się powiedzie: "
              "10 potwierdzeń Rate + 5 GRU. Brak importu connectome.")
        return
    if root.exists() and any(root.iterdir()) and not (root / "suite.json").exists():
        ap.error("Niepusty katalog bez manifestu. Wybierz nowy --root.")
    root.mkdir(parents=True, exist_ok=True)
    save_json(root / "suite.json", manifest, frozen=True)
    execute(root, base, args.test_episodes, args.stage)


if __name__ == "__main__":
    main()
