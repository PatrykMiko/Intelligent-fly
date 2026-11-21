"""Wersjonowane protokoły ewaluacji; stare checkpointy zachowują legacy_v1."""
import numpy as np
import torch
import torch.nn.functional as F

from task import SPLITS, make_batch, encode_screen, to_bits
from task.generator import MOVE_OP, MOVE_X

EVAL_SPLITS = tuple(s for s in SPLITS if s != "train")
PROTOCOLS = ("legacy_v1", "independent_v2")
KEYS = ("screens", "legs_in", "targets", "measure")


def to_torch(batch, device):
    return {k: torch.as_tensor(batch[k]).to(device) for k in KEYS}


def make_eval_sets(splits, task_cfg, n_episodes, device, protocol="legacy_v1", selected=EVAL_SPLITS):
    if n_episodes < 1 or protocol not in PROTOCOLS or not set(selected) <= set(EVAL_SPLITS):
        raise ValueError("Niepoprawna liczba epizodów, podziały lub protokół ewaluacji")
    legacy_rng = np.random.default_rng(task_cfg.split_seed + 12345)
    out = {}
    for i, split in enumerate(EVAL_SPLITS):
        if protocol == "legacy_v1":
            # Generujemy również pominięte podziały, by zachować historyczny strumień RNG.
            batch = make_batch(splits, split, n_episodes, task_cfg, legacy_rng)
        elif split in selected:
            rng = np.random.default_rng(np.random.SeedSequence([task_cfg.split_seed, 12345, i]))
            batch = make_batch(splits, split, n_episodes, task_cfg, rng)
        else:
            continue
        if split in selected:
            out[split] = to_torch(batch, device)
    return out


@torch.no_grad()
def evaluate(model, data, chunk=256):
    if chunk < 1:
        raise ValueError("chunk musi być dodatni")
    was_training = model.training
    model.eval()
    steps = loss_sum = exact_sum = 0.0
    bit_sum = torch.zeros(6, device=next(model.parameters()).device)
    try:
        for i in range(0, len(data["screens"]), chunk):
            b = {k: v[i:i + chunk].to(bit_sum.device) for k, v in data.items() if k in KEYS}
            logits = model(b["screens"], b["legs_in"])
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Niefinitywne logity w ewaluacji")
            tgt, mask = b["targets"], b["measure"].float()
            correct = ((logits > 0).float() == tgt).float()
            loss_sum += float((F.binary_cross_entropy_with_logits(logits, tgt, reduction="none").mean(-1) * mask).sum())
            exact_sum += float((correct.amin(-1) * mask).sum())
            bit_sum += (correct * mask[..., None]).sum((0, 1))
            steps += float(mask.sum())
        if steps == 0:
            raise ValueError("Brak kroków z measure=True; nie można ocenić modelu")
        return {"loss": loss_sum / steps, "exact": exact_sum / steps,
                "bit_acc": (bit_sum / steps).tolist(), "n_steps": int(steps)}
    finally:
        model.train(was_training)


def exhaustive_sets(splits, task_cfg, model, device="cpu", selected=EVAL_SPLITS):
    from models.baselines import LinearModel, MLPModel
    if task_cfg.legs_mode != "teacher" or task_cfg.screen_noise != 0:
        raise ValueError("Pełna tabela wymaga teacher i braku szumu")
    if not isinstance(model, (LinearModel, MLPModel)) and not getattr(model, "reset_each_step", False):
        raise ValueError("Pełna tabela jest przeznaczona tylko dla modeli bez pamięci")
    out = {}
    for split in selected:
        states, moves = np.nonzero(splits.criteria[split])
        op, x = MOVE_OP[moves], MOVE_X[moves]
        batch = {"screens": encode_screen(op, x, task_cfg.screen_encoding)[:, None],
                 "legs_in": to_bits(states).astype(np.float32)[:, None],
                 "targets": to_bits(splits.next_state[states, moves]).astype(np.float32)[:, None],
                 "measure": np.ones((len(states), 1), dtype=bool)}
        out[split] = to_torch(batch, device)
    return out


@torch.no_grad()
def rollout(model, data, chunk=64):
    """Teacher model w zamkniętej pętli. Wszystkie kroki (także wypełniacze) tworzą trajektorię."""
    if chunk < 1:
        raise ValueError("chunk musi być dodatni")
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    from models.baselines import LinearModel, MLPModel
    independent = isinstance(model, (LinearModel, MLPModel)) or getattr(model, "reset_each_step", False)
    correctness = []
    try:
        for start in range(0, len(data["screens"]), chunk):
            screens = data["screens"][start:start + chunk].to(device)
            legs = torch.zeros_like(data["legs_in"][start:start + chunk], device=device)
            legs[:, 0] = data["legs_in"][start:start + chunk, 0].to(device)
            targets = data["targets"][start:start + chunk].to(device)
            ok = []
            for t in range(screens.shape[1]):
                begin = t if independent else 0
                logits = model(screens[:, begin:t + 1], legs[:, begin:t + 1])[:, -1]
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Niefinitywne logity w rollout")
                pred = (logits > 0).to(legs.dtype)
                ok.append((pred == targets[:, t]).all(-1))
                if t + 1 < screens.shape[1]:
                    legs[:, t + 1] = pred
            correctness.append(torch.stack(ok, 1).cpu())
        correct = torch.cat(correctness)
        prefix = correct.long().cumprod(1).sum(1)
        return {"step_exact": float(correct.float().mean()), "final_state_exact": float(correct[:, -1].float().mean()),
                "episode_exact": float(correct.all(1).float().mean()), "mean_correct_prefix": float(prefix.float().mean()),
                "per_step_exact": correct.float().mean(0).tolist(), "n_episodes": len(correct),
                "seq_len": correct.shape[1], "scope": "all_steps_including_fillers"}
    finally:
        model.train(was_training)
