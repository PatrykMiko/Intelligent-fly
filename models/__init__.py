"""Fabryka modeli. Wspólny interfejs: model(screens, legs) -> logity (B, T, 6)."""
from __future__ import annotations

from graphs import GraphSpec, apply_control, make_random_layered

from .baselines import LinearModel, MLPModel, RecurrentModel, TinyTransformer
from .rate import RateModel

MODEL_NAMES = ("linear", "mlp", "elman", "gru", "lstm", "transformer", "rate")


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_graph(gcfg: dict) -> GraphSpec:
    """Graf z configu: random_layered lub npz (GraphSpec), z opcjonalną kontrolą."""
    gcfg = dict(gcfg or {})
    kind = gcfg.pop("kind", "random_layered")
    control = gcfg.pop("control", "none")
    control_seed = gcfg.pop("control_seed", 0)
    if kind == "npz":
        g = GraphSpec.load(**gcfg)
    elif kind == "random_layered":
        g = make_random_layered(**gcfg)
    else:
        raise NotImplementedError("Nieznany rodzaj grafu; connectome przygotuj przez scripts.prepare_connectome i użyj kind=npz")
    return apply_control(g, control, seed=control_seed).validate()


def build_model(name: str, hidden: int = 128, graph: GraphSpec | None = None, **kw):
    if name == "linear":
        return LinearModel()
    if name == "mlp":
        return MLPModel(hidden=hidden, **kw)
    if name in ("elman", "gru", "lstm"):
        return RecurrentModel(kind=name, hidden=hidden)
    if name == "transformer":
        return TinyTransformer(hidden=hidden, **kw)
    if name == "rate":
        if graph is None:
            raise ValueError("model rate wymaga grafu (sekcja model.graph w configu)")
        return RateModel(graph, **kw)
    raise ValueError(f"model musi być z {MODEL_NAMES}")


def build_model_from_cfg(cfg: dict, graph: GraphSpec | None = None):
    m = dict(cfg["model"])
    name = m.pop("name")
    graph_cfg = m.pop("graph", None)
    graph = (graph if graph is not None else build_graph(graph_cfg)) if name == "rate" else None
    if name == "rate" and m.get("reset_each_step", False) and cfg.get("task", {}).get("legs_mode") == "init_only":
        raise ValueError("reset_each_step usuwa pamięć wymaganą przez init_only")
    return build_model(name, graph=graph, **m)


def match_hidden(name: str, budget: int, candidates=range(2, 1025), **kw) -> tuple[int, int]:
    """Krok 16: rozmiar `hidden`, przy którym model `name` ma liczbę parametrów najbliższą `budget`.

    Zwraca (hidden, liczba_parametrów).
    """
    best = None
    for h in candidates:
        n = count_params(build_model(name, hidden=h, **kw))
        if best is None or abs(n - budget) < abs(best[1] - budget):
            best = (h, n)
        if n > budget * 1.5:
            break
    return best
