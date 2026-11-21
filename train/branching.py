"""Jawna kontynuacja ukończonego Rate w nowym katalogu, z zachowaniem stanu AdamW i RNG."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch
import yaml

from train.checkpoints import atomic_save, load_checkpoint, model_from_checkpoint
from train.train import build_optimizer, load_config, runtime_info, source_fingerprint, write_json
from train.validation_gate import ValidationGate


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inspect_parent(directory, *, allow_untriggered_gate=False):
    directory = Path(directory).resolve()
    ck = load_checkpoint(directory / "last.pt")
    cfg = load_config(directory / "config.yaml")
    result = json.loads((directory / "results.json").read_text())
    env = json.loads((directory / "environment.json").read_text())
    from_gate = cfg['train']['lr_schedule'] == 'validation_gate' and allow_untriggered_gate
    expected_end = cfg['train']['validation_gate']['max_high_steps'] if from_gate else cfg['train']['steps']
    required = {"optimizer", "numpy_rng", "torch_rng", "cuda_rng", "last_eval", "graph_artifact"}
    if ck.get("format_version") != 2 or not required.issubset(ck):
        raise ValueError(f"Rodzic nie zawiera pełnego stanu treningu: {directory}")
    if (ck["cfg"] != cfg or result["status"] != "complete" or ck["step"] != expected_end
            or ck["step"] != result["steps"] or result["seed"] != cfg["seed"]
            or ck["source_sha256"] != result["source_sha256"] or ck["source_sha256"] != env["source_sha256"]
            or ck["last_eval"]["val"] != result["final"]["val"]):
        raise ValueError(f"Niezgodny lub nieukończony rodzic: {directory}")
    if (cfg["model"]["name"] != "rate" or not cfg["model"].get("reset_each_step")
            or cfg["task"]["screen_encoding"] != "binary" or cfg["task"]["legs_mode"] != "teacher"
            or (cfg["train"]["lr_schedule"] != "constant" and not from_gate) or ck["scheduler"] is not None
            or cfg["train"].get("evaluate_tests", False)):
        raise ValueError("Kontynuacja wymaga Rate binary/teacher/reset ze stałym LR i bez testów w treningu")
    if (directory / "failure.json").exists():
        raise ValueError(f"Rodzic ma zapisaną awarię: {directory}")
    if ck["graph_artifact"]["file"] != "graph.npz":
        raise ValueError("Oczekiwany lokalny snapshot graph.npz")
    # Weryfikuje hash grafu i zgodność parametrów modelu, także dla starszego hasha kodu.
    model = model_from_checkpoint(ck, directory / "last.pt")
    if ck["graph_artifact"]["sha256"] != result["graph_sha256"]:
        raise ValueError("Graf rodzica nie odpowiada results.json")
    files = ["last.pt", "graph.npz", "graph_report.json", "config.yaml", "results.json",
             "environment.json", "metrics.csv", "telemetry.csv"]
    if from_gate:
        gate = ValidationGate(cfg['train'])
        start = ck.get('lineage', {}).get('start_step', 0)
        with (directory / 'metrics.csv').open(newline='') as f:
            rows = [v for v in csv.DictReader(f) if v['split'] == 'val']
        expected_steps = list(range(start + cfg['train']['eval_every'], expected_end + 1, cfg['train']['eval_every']))
        if start:
            expected_steps.insert(0, start)
        if [int(v['step']) for v in rows] != expected_steps:
            raise ValueError('Niepełna walidacja rodzica adaptacyjnego')
        for row in rows:
            gate.observe(int(row['step']), float(row['exact']))
        if (gate.state['trigger_step'] is not None or gate.state != ck.get('validation_gate')
                or gate.result(ck['step']) != result.get('validation_gate')):
            raise ValueError('Rodzic musi zakończyć limit bez redukcji LR')
        expected_lrs = {g['group_name']: g['lr'] for g in build_optimizer(model, cfg['train']).param_groups}
        actual_lrs = {g['group_name']: g['lr'] for g in ck['optimizer']['param_groups']}
        if actual_lrs != expected_lrs:
            raise ValueError('Rodzic ma zmienione LR optymalizatora')
        if ck.get('lineage') != result.get('lineage'):
            raise ValueError('Niezgodne pochodzenie rodzica')
        if 'lineage' in ck:
            if json.loads((directory / 'parent.json').read_text()) != ck['lineage']:
                raise ValueError('Niezgodny parent.json rodzica')
            files.append('parent.json')
    info = {"directory": str(directory), "step": ck["step"], "seed": cfg["seed"],
            "source_sha256": ck["source_sha256"], "files": {f: file_hash(directory / f) for f in files},
            "validation": ck["last_eval"]["val"]["exact"], "threads": env["threads"]}
    return ck, info


def branch_config(parent, root, name, extra_steps, lr_scale, device, *, validation_gate=None, allow_untriggered_gate=False):
    ck, info = inspect_parent(parent, allow_untriggered_gate=allow_untriggered_gate)
    if extra_steps < 1 or lr_scale not in (1.0, 0.1):
        raise ValueError("Dodatni budżet i LR ×1 lub ×0,1 są wymagane")
    cfg = copy.deepcopy(ck["cfg"])
    cfg.update(name=name, out_dir=str(Path(root).resolve()), device=device)
    cfg["train"].update(steps=ck["step"] + extra_steps, lr=cfg["train"]["lr"] * lr_scale,
                         num_threads=info["threads"])
    if ck['cfg']['train']['lr_schedule'] == 'validation_gate':
        if validation_gate is not None:
            raise ValueError('Kontrola po limicie wymaga stałego LR')
        cfg['train']['lr_schedule'] = 'constant'
        cfg['train'].pop('validation_gate')
    if validation_gate is not None:
        if lr_scale != 1.0 or ck['step'] > validation_gate['min_high_steps']:
            raise ValueError('Adaptacyjna gałąź wymaga początkowego LR i rodzica przed progiem czasowym')
        cfg['train'].update(lr_schedule='validation_gate', validation_gate=copy.deepcopy(validation_gate))
        ValidationGate(cfg['train'])
    return cfg, info


def prepare_branch(parent, cfg, *, expected_parent=None, allow_untriggered_gate=False):
    """Tworzy nowy punkt startowy atomowo. Oryginalne checkpointy i logi pozostają niezmienione."""
    parent = Path(parent).resolve()
    ck, info = inspect_parent(parent, allow_untriggered_gate=allow_untriggered_gate)
    if expected_parent is not None and info != expected_parent:
        raise ValueError("Rodzic zmienił się od zamknięcia protokołu")
    scale = cfg["train"]["lr"] / ck["cfg"]["train"]["lr"]
    expected, _ = branch_config(parent, cfg["out_dir"], cfg["name"], cfg["train"]["steps"] - ck["step"],
                                scale, cfg["device"], validation_gate=cfg['train'].get('validation_gate'),
                                allow_untriggered_gate=allow_untriggered_gate)
    if cfg != expected:
        raise ValueError("Gałąź może zmieniać wyłącznie LR, budżet, lokalizację i jawne ustawienia środowiska")
    destination = Path(cfg["out_dir"]) / cfg["name"] / f"seed{cfg['seed']}"
    lineage = {"kind": "constant_rate_continuation_v1", "parent": info, "lr_scale": scale,
               "source_sha256": source_fingerprint(), "start_step": ck["step"],
               "best_scope": "parent_last_and_continuation_only", "config": cfg}
    if cfg['train']['lr_schedule'] == 'validation_gate':
        lineage['kind'] = 'validation_gate_continuation_v1'
    elif ck['cfg']['train']['lr_schedule'] == 'validation_gate':
        lineage['kind'] = 'untriggered_gate_to_constant_v1'
    if destination.exists():
        path = destination / "parent.json"
        if not path.exists() or json.loads(path.read_text()) != lineage:
            raise ValueError(f"Inna lub niekompletna gałąź: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".seed{cfg['seed']}-fork-", dir=destination.parent))
    try:
        for filename in ("graph.npz", "graph_report.json"):
            shutil.copyfile(parent / filename, staging / filename)
        (staging / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        torch.set_num_threads(cfg["train"]["num_threads"])
        write_json(staging / "environment.json", runtime_info(torch.device(cfg["device"])))
        write_json(staging / "parent.json", lineage)
        for filename in ("metrics.csv", "telemetry.csv"):
            with (parent / filename).open(newline="") as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames
                rows = [r for r in reader if int(r["step"]) == ck["step"]
                        and (filename != "metrics.csv" or r["split"] == "val")]
            if len(rows) != 1:
                raise ValueError(f"Brak jednoznacznego pomiaru końcowego rodzica: {filename}")
            row = rows[0]
            if filename == "metrics.csv" and abs(float(row["exact"]) - info["validation"]) > 1e-9:
                raise ValueError("Walidacja rodzica nie zgadza się z checkpointem")
            if filename == "telemetry.csv":
                row["seconds"] = 0.0
                for field in fields:
                    if field.startswith("lr/"):
                        row[field] = float(row[field]) * scale
            with (staging / filename).open("w", newline="") as f:
                writer = csv.DictWriter(f, fields)
                writer.writeheader(); writer.writerow(row)
        # Nowa gałąź ma własny hash kodu i jawną historię pochodzenia. Zwykłe resume nadal wymaga identycznego kodu/configu.
        child = copy.deepcopy(ck)
        child.update(cfg=copy.deepcopy(cfg), source_sha256=source_fingerprint(), lineage=lineage, seconds=0.0,
                     best_val_exact=info["validation"], best_step=ck["step"], best_metrics=copy.deepcopy(ck["last_eval"]))
        child.pop('validation_gate', None)
        if cfg['train']['lr_schedule'] == 'validation_gate':
            gate = ValidationGate(cfg['train'])
            if ck['step'] % cfg['train']['eval_every'] == 0:
                # Zlicz punkt początkowy tak samo jak trening od zera.
                if gate.observe(ck['step'], info['validation']):
                    raise ValueError('Próg adaptacyjny nie może być spełniony już w punkcie rozwidlenia')
            child['validation_gate'] = gate.state
        for group in child["optimizer"]["param_groups"]:
            group["lr"] *= scale
            if "initial_lr" in group:
                group["initial_lr"] *= scale
        for filename in ("initial.pt", "last.pt", "best.pt"):
            atomic_save(child, staging / filename)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination
