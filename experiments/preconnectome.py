"""Powtarzalna procedura do momentu rozpoczęcia pracy z connectome.

python -m experiments.preconnectome --stage smoke
python -m experiments.preconnectome --stage all --device cuda
Ponowne wywołanie omija zakończone biegi i wznawia przerwane. Nie zmienia konfiguracji istniejącej serii.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics

import torch

from graphs import CONTROLS
from scripts.eval_checkpoints import eval_run
from train.train import load_config, run, source_fingerprint, write_json

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2, 3, 4)
VARIANTS = {
    "rate_const10k": {"lr": 0.003, "lr_schedule": "constant"},
    "rate_cos10k": {"lr": 0.003, "lr_schedule": "cosine"},
    "rate_cos10k_lr001": {"lr": 0.001, "lr_schedule": "cosine"},
}
THRESHOLDS = {"mean_val_min": 0.75, "worst_val_min": 0.50, "sd_val_max": 0.15}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def ensure_run(cfg):
    directory = Path(cfg["out_dir"]) / cfg["name"] / f"seed{cfg['seed']}"
    if directory.exists() and any(directory.iterdir()):
        if not (directory / "config.yaml").exists() or load_config(directory / "config.yaml") != cfg:
            raise ValueError(f"Istniejący bieg ma inną konfigurację: {directory}")
        environment = json.loads((directory / "environment.json").read_text())
        if environment["source_sha256"] != source_fingerprint():
            raise ValueError(f"Bieg powstał z inną wersją kodu: {directory}; użyj nowego --root")
        if (directory / "results.json").exists():
            result = json.loads((directory / "results.json").read_text())
            if result.get("status") != "complete":
                raise ValueError(f"Nieukończony results.json: {directory}")
            print(f"pomijam ukończony {directory}", flush=True)
            return result
        if not (directory / "last.pt").exists():
            raise ValueError(f"Brak checkpointu do wznowienia: {directory}; zachowaj katalog i użyj nowego --root")
        print(f"wznawiam {directory}", flush=True)
        return run(cfg, resume=True)
    return run(cfg)


def smoke(root, device="cpu"):
    """Test integracyjny wszystkich kontroli na małym grafie; nie jest wynikiem jakościowym."""
    for control in CONTROLS:
        cfg = load_config(ROOT / "experiments/configs/rate_stable.yaml")
        cfg.update(name=f"smoke_{control}", seed=0, device=device, out_dir=str(root / f"smoke_{device}"))
        cfg["task"]["seq_len"] = 3
        cfg["model"]["graph"].update(n_input=8, n_sensor=6, n_hidden=16, n_hidden_layers=1,
                                     motor_per_leg=2, p_ff=0.5, p_rec=0.1, p_fb=0.1, control=control)
        cfg["train"].update(steps=4, batch_size=4, microbatch_size=8, eval_episodes=8,
                             eval_every=2, log_every=1, diagnostic_batch_size=2, num_threads=1)
        ensure_run(cfg)
        directory = Path(cfg["out_dir"]) / cfg["name"] / "seed0"
        eval_run(directory, episodes=8, device=device, exhaustive=True, closed_loop=True, save=True)
    write_json(root / "smoke.json", {"status": "passed", "controls": list(CONTROLS),
                                     "quality_evidence": False, "device": device, "source_sha256": source_fingerprint()})


def configuration(base, name, seed, changes=None):
    cfg = copy.deepcopy(base)
    cfg.update(name=name, seed=seed)
    if changes:
        cfg["train"].update(changes)
    return cfg


def rows_for(root, name):
    rows = []
    for seed in SEEDS:
        directory = root / name / f"seed{seed}"
        path = directory / "results.json"
        if not path.exists():
            raise ValueError(f"Brakuje ukończonego ziarna: {path}")
        result = json.loads(path.read_text())
        if result.get("status") != "complete" or result["seed"] != seed:
            raise ValueError(f"Niepoprawny wynik: {path}")
        rows.append(result)
    return rows


def stats(rows):
    values = [r["best"]["val"]["exact"] for r in rows]
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values), "min": min(values), "seeds": values}


def selection(root):
    summaries = {name: stats(rows_for(root, name)) for name in VARIANTS}
    baseline = summaries["rate_const10k"]
    # Audyt: wzrost średniej bez pogorszenia najgorszego ziarna i rozrzutu.
    eligible = [name for name, s in summaries.items()
                if s["mean"] >= baseline["mean"] and s["min"] >= baseline["min"] and s["sd"] <= baseline["sd"]]
    chosen = max(eligible, key=lambda name: summaries[name]["mean"])
    result = {"selected": chosen, "criterion": "validation_mean_with_nonworse_min_and_sd_vs_constant",
              "variants": summaries, "thresholds": THRESHOLDS,
              "validation_fingerprint": digest(summaries)}
    path = root / "selection.json"
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError("Wyniki walidacji zmieniły się po zamknięciu wyboru; użyj nowego --root")
    write_json(path, result)
    print(f"Wybrano na walidacji: {chosen}", flush=True)
    return result


def confirmation_configs(base, chosen):
    selected = configuration(base, chosen, 0, VARIANTS[chosen])
    binary = copy.deepcopy(selected)
    binary["name"], binary["task"]["screen_encoding"] = "rate_confirm_binary", "binary"
    graph = copy.deepcopy(selected)
    graph["name"], graph["model"]["graph"]["seed"] = "rate_confirm_graph1", 1
    split = copy.deepcopy(selected)
    split["name"], split["task"]["split_seed"] = "rate_confirm_split1", 1
    gru = copy.deepcopy(selected)
    gru["name"], gru["model"] = "gru_reference", {"name": "gru", "hidden": 60}
    gru["train"].update(lr=0.003, lr_schedule="cosine", weight_decay=0.0, microbatch_size=64)
    return [binary, graph, split, gru]


def selected_evaluation(root, base, chosen, episodes):
    names = list(dict.fromkeys(["rate_const10k", chosen] + [c["name"] for c in confirmation_configs(base, chosen)]))
    for name in names:
        for seed in SEEDS:
            directory = root / name / f"seed{seed}"
            result = rows_for(root, name)[seed]
            path = directory / "best_evaluation.json"
            if path.exists():
                saved = json.loads(path.read_text())
                if (saved["eval_episodes"] == episodes and saved["step"] == result["best_step"]
                        and saved["eval_protocol"] == result["eval_protocol"]
                        and saved["graph_sha256"] == result["graph_sha256"]
                        and saved["task"] == result["task"] and saved.get("source_sha256") == result.get("source_sha256")):
                    continue
                raise ValueError(f"Istnieje inny protokół ewaluacji: {path}")
            print(f"test końcowy {name} seed{seed}", flush=True)
            eval_run(directory, episodes=episodes, device=base["device"], exhaustive=name != "gru_reference",
                     closed_loop=True, save=True, chunk=base["train"]["eval_chunk"])


def report(root, base, chosen):
    names = list(dict.fromkeys(["rate_const10k", chosen] + [c["name"] for c in confirmation_configs(base, chosen)]))
    summaries, checks = {}, {}
    for name in names:
        rows = rows_for(root, name)
        evaluations = [json.loads((root / name / f"seed{s}/best_evaluation.json").read_text()) for s in SEEDS]
        for row, evaluation in zip(rows, evaluations):
            if (evaluation["step"] != row["best_step"] or evaluation["task"] != row["task"]
                    or evaluation["eval_protocol"] != row["eval_protocol"]
                    or evaluation["graph_sha256"] != row["graph_sha256"]
                    or evaluation.get("source_sha256") != row.get("source_sha256")):
                raise ValueError(f"Nieaktualna lub niezgodna ocena: {name} seed{row['seed']}")
        expected_episodes = json.loads((root / "suite.json").read_text())["test_episodes"]
        if any(e["eval_episodes"] != expected_episodes for e in evaluations):
            raise ValueError(f"Inna liczba epizodów niż w zamkniętym protokole: {name}")
        summaries[name] = {"validation": stats(rows), "test_pairs": {}, "test_x": {}, "test_states": {}}
        for split in ("test_pairs", "test_x", "test_states"):
            values = [r["metrics"][split]["exact"] for r in evaluations]
            summaries[name][split] = {"mean": statistics.fmean(values), "sd": statistics.stdev(values), "min": min(values)}
        summaries[name]["rollout_episode_test_pairs"] = statistics.fmean(
            r["rollout"]["test_pairs"]["episode_exact"] for r in evaluations)
        summaries[name]["measured_steps_test_pairs"] = [r["metrics"]["test_pairs"]["n_steps"] for r in evaluations]
    for name in (chosen, "rate_confirm_graph1", "rate_confirm_split1"):
        s = summaries[name]["validation"]
        checks[f"stability/{name}"] = (s["mean"] >= THRESHOLDS["mean_val_min"] and s["min"] >= THRESHOLDS["worst_val_min"]
                                        and s["sd"] <= THRESHOLDS["sd_val_max"])
        checks[f"reachability/{name}"] = all(json.loads((root / name / f"seed{s}/graph_report.json").read_text())[
            "all_legs_receive_both_inputs"] for s in SEEDS)
    smoke_path = root / "smoke.json"
    smoke_result = json.loads(smoke_path.read_text()) if smoke_path.exists() else {}
    checks["control_smoke"] = (smoke_result.get("source_sha256") == source_fingerprint()
                                and smoke_result.get("device") == base["device"])
    checks["full_training_budget"] = base["train"]["steps"] >= 10000
    checks["complete_seeds"] = True  # rows_for odrzuca brak któregokolwiek z pięciu ziaren.
    checks["no_recorded_failures"] = not any(root.glob("*/seed*/failure.json"))
    result = {"status": "ready_for_connectome_data" if all(checks.values()) else "needs_review",
              "selected": chosen, "thresholds": THRESHOLDS, "checks": checks, "results": summaries,
              "note": "Progi są roboczą bramką stabilności, nie dowodem przewagi struktury biologicznej."}
    write_json(root / "readiness.json", result)
    lines = ["# Wyniki przygotowania do connectome", "", f"Status: **{result['status']}**. Wybrany wariant: `{chosen}`.", "",
             "Wszystkie liczby: best.pt wybrany na walidacji, pięć ziaren. Kodowanie i podział zależą od wariantu.", "",
             "| wariant | val średnia ± sd | val minimum | test pary | test X | test stany | cały epizod ze sprzężeniem |",
             "|---|---|---|---|---|---|---|"]
    for name, row in summaries.items():
        val = row["validation"]
        fmt = lambda d: f"{d['mean']:.3f} ± {d['sd']:.3f}"
        lines.append(f"| {name} | {fmt(val)} | {val['min']:.3f} | {fmt(row['test_pairs'])} | {fmt(row['test_x'])} | "
                     f"{fmt(row['test_states'])} | {row['rollout_episode_test_pairs']:.3f} |")
    lines += ["", "`test_x` na onehot_signed jest kontrolą ograniczenia kodowania. Nowe X oceniaj na rate_confirm_binary.", "",
              "## Warunki przejścia", ""]
    lines += [f"- {'OK' if ok else 'DO SPRAWDZENIA'}: {key}" for key, ok in checks.items()]
    lines += ["", "Przed importem danych biologicznych trzeba jeszcze potwierdzić źródło, licencję, format i mapowanie ról neuronów.",
              "Pełna tabela trójek, metryki per bit i rollout znajdują się w best_evaluation.json każdego ziarna."]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Raport: {root / 'report.md'}; status: {result['status']}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["smoke", "train", "select", "confirm", "evaluate", "report", "all"], default="all")
    ap.add_argument("--root", type=Path, default=Path("runs/preconnectome"))
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--test-episodes", type=int, default=2048)
    ap.add_argument("--microbatch", type=int, default=256)
    args = ap.parse_args()
    if min(args.steps, args.episodes, args.test_episodes, args.microbatch) < 1:
        ap.error("Rozmiary i liczba kroków muszą być dodatnie")
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == "smoke":
        smoke_device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        if smoke_device == "cuda" and not torch.cuda.is_available():
            ap.error("Wybrano CUDA, ale PyTorch nie widzi GPU")
        smoke(root, smoke_device)
        return
    if args.stage in ("select", "report"):
        manifest = json.loads((root / "suite.json").read_text())
        chosen = selection(root)["selected"]
        if args.stage == "report":
            report(root, manifest["base"], chosen)
        return
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.stage in ("all", "train", "confirm", "evaluate") and device == "cpu" and args.device != "cpu":
        ap.error("Brak CUDA. Uruchom na laptopie z GPU albo jawnie wybierz --device cpu.")
    if device == "cuda" and not torch.cuda.is_available():
        ap.error("Wybrano CUDA, ale PyTorch nie widzi GPU")
    base = load_config(ROOT / "experiments/configs/rate_stable.yaml")
    base.update(out_dir=str(root), device=device)
    base["train"].update(steps=args.steps, eval_episodes=args.episodes, microbatch_size=args.microbatch)
    manifest = {"base": base, "seeds": list(SEEDS), "variants": VARIANTS, "test_episodes": args.test_episodes,
                "thresholds": THRESHOLDS, "source_sha256": source_fingerprint()}
    manifest_path = root / "suite.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        ap.error("Istniejąca seria ma inną konfigurację lub kod. Zachowaj parametry albo wybierz nowy --root.")
    write_json(manifest_path, manifest)
    if args.stage == "all":
        smoke(root, device)
    if args.stage in ("all", "train"):
        for name, changes in VARIANTS.items():
            for seed in SEEDS:
                ensure_run(configuration(base, name, seed, changes))
    if args.stage == "train":
        return
    chosen = selection(root)["selected"]
    if args.stage == "select":
        return
    if args.stage in ("all", "confirm"):
        for cfg in confirmation_configs(base, chosen):
            for seed in SEEDS:
                ensure_run(configuration(cfg, cfg["name"], seed))
    if args.stage == "confirm":
        return
    if args.stage in ("all", "evaluate"):
        selected_evaluation(root, base, chosen, args.test_episodes)
    report(root, base, chosen)


if __name__ == "__main__":
    main()
