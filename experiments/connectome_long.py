"""Start albo wznowienie jednego długiego treningu na pełnym MaleCNS na GPU NVIDIA."""
import argparse
from pathlib import Path
import sys
import time

import torch

from experiments.worker_monitor import watch_worker
from graphs import GraphSpec
from scripts.prepare_connectome import lock, read_json, write_json
from train.train import load_config, run, source_fingerprint

CONFIG = Path("experiments/configs/connectome_long_es.yaml")
GRAPH_HASH = "9be5a0112f0239d46f50cd972ec34a26272768359154cee818c704aba7554795"


def train_or_resume(cfg):
    root = Path(cfg["out_dir"])
    directory = root / cfg["name"] / f"seed{cfg['seed']}"
    protocol = {"initialization": "fresh", "config": cfg, "source_sha256": source_fingerprint(),
                "graph_sha256": GRAPH_HASH}
    with lock(root / ".worker.lock"):
        manifest = root / "suite.json"
        if manifest.exists():
            if read_json(manifest) != protocol:
                raise ValueError(f"Zmieniono kod lub konfigurację serii {root}.")
        elif directory.exists():
            raise ValueError(f"Brak manifestu pochodzenia dla {directory}.")
        else:
            write_json(manifest, protocol)
        results = directory / "results.json"
        if results.exists():
            result = read_json(results)
            if result["status"] != "complete" or result["source_sha256"] != protocol["source_sha256"]:
                raise ValueError(f"Niezgodny raport {results}")
            print(f"Trening ukończony w kroku {result['steps']}. Wyniki: {results}")
            return
        resume = (directory / "last.pt").is_file()
        if resume:
            print("Wznowienie z ostatniego checkpointu.", flush=True)
        else:
            if directory.exists():
                # Przerwana inicjalizacja przed pierwszym atomowym zapisem kroku 0.
                if (directory / "best.pt").exists():
                    raise ValueError(f"Brak last.pt w rozpoczętym treningu {directory}")
                directory.rename(directory.with_name(f"incomplete-init-{time.time_ns()}"))
            print("Start od kroku 0. Przygotowuję pełny graf i świeży model.", flush=True)
        result = run(cfg, resume=resume)
        print(f"Koniec w kroku {result['steps']}. Wybrany krok {result['best_step']}. Wyniki: {results}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="sprawdź graf, ustawienia i dostępność GPU")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    cfg = load_config(CONFIG)
    if not (args.check or args.worker):
        root = Path(cfg["out_dir"])
        with lock(root / ".train.lock"):
            watch_worker([sys.executable, "-u", "-m", "experiments.connectome_long", "--worker"],
                         root, "train", timeout=1800)
        return
    graph = Path(cfg["model"]["graph"]["path"])
    if not graph.is_file() or GraphSpec.load(graph).fingerprint() != GRAPH_HASH:
        parser.error(f"Brak lub niezgodna suma pełnego grafu {graph}")
    print("MaleCNS v1.0: graf zgodny. Start 0, bez limitu kroków, batch 1024, porcja 32.")
    if not torch.cuda.is_available():
        parser.error("PyTorch nie ma dostępu do CUDA. Sprawdź nvidia-smi w terminalu i instalację PyTorch.")
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu.name}, {gpu.total_memory / 2**30:.1f} GiB. PyTorch {torch.__version__}", flush=True)
    if args.worker:
        train_or_resume(cfg)


if __name__ == "__main__":
    main()
