"""Resumable training loop.

    python -m motiondiff.train --data data/processed/cmu_actions.npz --run runs/main
Re-running the same command resumes from runs/main/last.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import MotionDataset, load_npz, subject_split
from .diffusion import Diffusion
from .model import MotionDenoiser
from .representation import from_features


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def geometric_losses(pred, target, mean, std, foot_idx):
    """MDM-style auxiliary losses on joint positions: velocity + foot contact."""
    p = from_features(pred * std + mean)
    g = from_features(target * std + mean)
    vel_loss = F.mse_loss(p[:, 1:] - p[:, :-1], g[:, 1:] - g[:, :-1])
    gf = g[:, :, foot_idx]
    contact = ((gf[:, 1:, :, 1] < 0.05) & ((gf[:, 1:] - gf[:, :-1]).norm(dim=-1) < 0.01)).float()
    pf_vel = p[:, 1:, foot_idx] - p[:, :-1, foot_idx]
    foot_loss = ((pf_vel ** 2).sum(-1) * contact).sum() / contact.sum().clamp_min(1)
    return vel_loss, foot_loss


def lr_scale(step: int, total: int, warmup: int = 1000) -> float:
    """Linear warmup then cosine decay. Warmup is capped at 10% of the run so short
    runs still reach the configured learning rate."""
    warmup = max(1, min(warmup, total // 10))
    return min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))


def build(cfg: dict, data: dict):
    feat_dim = data["motions"].shape[2] * 3
    return MotionDenoiser(feat_dim, len(data["actions"]), max_len=data["motions"].shape[1],
                          d_model=cfg["d_model"], n_layers=cfg["layers"], n_heads=cfg["heads"],
                          dropout=cfg["dropout"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/cmu_actions.npz")
    ap.add_argument("--run", default="runs/main")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--cond-drop", type=float, default=0.1)
    ap.add_argument("--w-vel", type=float, default=1.0)
    ap.add_argument("--w-foot", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop (and checkpoint) after this long")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    dev = pick_device(a.device)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    data = load_npz(a.data)
    tr_idx, te_idx = subject_split(data["subjects"])
    ds = MotionDataset(data, tr_idx, mirror=True)
    names = [str(n) for n in data["joint_names"]]
    foot_idx = [names.index(n) for n in ("lfoot", "ltoes", "rfoot", "rtoes")]
    cfg = dict(d_model=a.d_model, layers=a.layers, heads=a.heads, dropout=a.dropout)

    model = build(cfg, data).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    step = 0
    ckpt_path = run / "last.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); step = ck["step"]
        torch.set_rng_state(ck["rng"].cpu())
        print(f"resumed from step {step}")

    def save(path):
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "step": step, "rng": torch.get_rng_state(), "cfg": cfg,
                    "mean": ds.mean, "std": ds.std, "data": a.data,
                    "actions": [str(x) for x in data["actions"]]}, tmp)
        tmp.replace(path)

    # class-balanced sampling; one "epoch" = len(ds) draws, the loader is re-created as needed
    sampler = WeightedRandomSampler(ds.class_weights(len(data["actions"])), num_samples=max(len(ds), a.batch))
    dl = DataLoader(ds, batch_size=a.batch, sampler=sampler, drop_last=True)

    def batches():
        while True:
            yield from dl
    loader = batches()
    diff = Diffusion()
    mean, std = ds.mean.to(dev), ds.std.to(dev)
    print(f"device={dev} train_windows={len(ds)} test_windows={len(te_idx)} "
          f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    log = open(run / "log.jsonl", "a")
    t0 = time.time(); last, last_step = t0, step
    model.train()
    while step < a.steps:
        x0, y = next(loader)
        x0, y = x0.to(dev), y.to(dev)
        y = torch.where(torch.rand(y.shape, device=dev) < a.cond_drop, model.n_actions, y)
        t = torch.randint(0, diff.steps, (x0.shape[0],), device=dev)
        noise = torch.randn_like(x0)
        pred = model(diff.q_sample(x0, t, noise), t, y)
        rec = F.mse_loss(pred, x0)
        vel, foot = geometric_losses(pred, x0, mean, std, foot_idx)
        loss = rec + a.w_vel * vel + a.w_foot * foot
        for g in opt.param_groups:
            g["lr"] = a.lr * lr_scale(step, a.steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); ema.update_parameters(model)
        step += 1
        if step % a.log_every == 0 or step == a.steps:
            now = time.time()
            rec_ = dict(step=step, loss=loss.item(), rec=rec.item(), vel=vel.item(), foot=foot.item(),
                        lr=opt.param_groups[0]["lr"], it_s=(step - last_step) / (now - last))
            last, last_step = now, step
            print(json.dumps(rec_)); log.write(json.dumps(rec_) + "\n"); log.flush()
        out_of_time = a.max_minutes and (time.time() - t0) / 60 > a.max_minutes
        if step % a.save_every == 0 or step == a.steps or out_of_time:
            save(ckpt_path)
            if step % (a.save_every * 5) == 0:
                save(run / f"step{step:07d}.pt")
        if out_of_time:
            print(f"time budget reached at step {step}")
            break
    save(ckpt_path)
    print(f"done: step {step}, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
