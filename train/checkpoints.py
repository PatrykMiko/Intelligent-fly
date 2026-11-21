"""Przenośne checkpointy: graf obok modelu, hash i wspólny odczyt dla narzędzi."""
from pathlib import Path

import torch

from graphs import GraphSpec
from models import build_model_from_cfg


def atomic_save(payload, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path):
    # Zawartość nowych checkpointów ograniczamy do tensorów i prostych typów.
    return torch.load(path, map_location="cpu", weights_only=True)


def model_from_checkpoint(checkpoint, path, device="cpu"):
    graph = None
    if "graph_artifact" in checkpoint:
        artifact = checkpoint["graph_artifact"]
        graph = GraphSpec.load(Path(path).parent / artifact["file"])
        if graph.fingerprint() != artifact["sha256"]:
            raise ValueError("Graf nie zgadza się z hashem zapisanym w checkpoincie")
    model = build_model_from_cfg(checkpoint["cfg"], graph=graph).to(device)
    model.load_state_dict(checkpoint["model"])
    return model


def load_model(path, device="cpu"):
    ck = load_checkpoint(path)
    return model_from_checkpoint(ck, path, device), ck
