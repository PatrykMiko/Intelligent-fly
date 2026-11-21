"""Telemetria na stałym batchu treningowym bez zmiany gradientów i losowania danych."""
import torch


@torch.no_grad()
def diagnose(model, data):
    result = {f"norm/{name}": float(p.norm()) for name, p in model.named_parameters()}
    if not hasattr(model, "gain"):
        return result
    alpha = model.alpha_logit.sigmoid()
    result.update(gain=float(model.gain), alpha_min=float(alpha.min()), alpha_mean=float(alpha.mean()),
                  alpha_max=float(alpha.max()))
    counts = torch.zeros(3, device=model.gain.device, dtype=torch.float64)
    original = model.act
    was_training = model.training

    def record(z):
        counts[0].add_((z.abs() > 2).sum())
        counts[1].add_(z.abs().sum())
        counts[2].add_(z.numel())
        return original(z)

    model.act = record
    try:
        model.eval()
        logits = model(data["screens"], data["legs_in"])
        result.update(saturation=float(counts[0] / counts[2]), mean_abs_preactivation=float(counts[1] / counts[2]),
                      mean_abs_logit=float(logits.abs().mean()))
    finally:
        model.act = original
        model.train(was_training)
    return result
