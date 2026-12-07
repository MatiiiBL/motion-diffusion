"""Gaussian diffusion with x0-prediction (as in MDM), cosine schedule, DDIM sampling
and classifier-free guidance."""
from __future__ import annotations

import math

import torch


def cosine_alphas_cumprod(n: int, s: float = 0.008) -> torch.Tensor:
    x = torch.linspace(0, n, n + 1, dtype=torch.float64)
    f = torch.cos(((x / n) + s) / (1 + s) * math.pi / 2) ** 2
    ac = f / f[0]
    betas = (1 - ac[1:] / ac[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


class Diffusion:
    def __init__(self, steps: int = 1000):
        self.steps = steps
        self.ac = cosine_alphas_cumprod(steps)

    def q_sample(self, x0, t, noise):
        ac = self.ac.to(x0.device)[t].view(-1, 1, 1)
        return ac.sqrt() * x0 + (1 - ac).sqrt() * noise

    def predict_x0(self, model, x, t, y, guidance: float):
        if guidance == 1.0:
            return model(x, t, y)
        null = torch.full_like(y, model.n_actions)
        both = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null]))
        cond, unc = both.chunk(2)
        return unc + guidance * (cond - unc)

    @torch.no_grad()
    def sample(self, model, y, shape, guidance: float = 2.5, ddim_steps: int = 50,
               generator: torch.Generator | None = None):
        if ddim_steps < 1:
            raise ValueError("ddim_steps must be >= 1")
        dev = y.device
        x = torch.randn(shape, generator=generator, device="cpu").to(dev)
        ts = torch.linspace(self.steps - 1, 0, ddim_steps).round().long().tolist()
        ac = self.ac.to(dev)
        for i, t in enumerate(ts):
            tt = torch.full((shape[0],), t, device=dev, dtype=torch.long)
            x0 = self.predict_x0(model, x, tt, y, guidance)
            if i == len(ts) - 1:
                x = x0
                break
            a, a_prev = ac[t], ac[ts[i + 1]]
            eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps  # deterministic DDIM (eta=0)
        return x
