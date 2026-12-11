"""Generate motions from a checkpoint and evaluate / export them.

    python -m motiondiff.sample --ckpt runs/main/last.pt --eval          # metrics vs held-out subjects
    python -m motiondiff.sample --ckpt runs/main/last.pt --export web/motions.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import metrics
from .dataset import load_npz, subject_split
from .diffusion import Diffusion
from .representation import from_features
from .train import build, pick_device


def load_model(ckpt_path: str, dev: torch.device, use_ema: bool = True):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    data = load_npz(ck["data"])
    model = build(ck["cfg"], data)
    if use_ema:
        sd = {k.removeprefix("module."): v for k, v in ck["ema"].items() if k.startswith("module.")}
    else:
        sd = ck["model"]
    model.load_state_dict(sd)
    return model.to(dev).eval(), ck, data


@torch.no_grad()
def generate(model, ck, labels, n_frames, dev, guidance=2.5, ddim_steps=50, seed=0, batch=64):
    diff = Diffusion()
    g = torch.Generator().manual_seed(seed)
    feat_dim = ck["mean"].numel()
    out = []
    for i in range(0, len(labels), batch):
        y = torch.as_tensor(labels[i:i + batch], device=dev)
        x = diff.sample(model, y, (len(y), n_frames, feat_dim), guidance, ddim_steps, g)
        x = x.cpu() * ck["std"] + ck["mean"]
        out.append(from_features(x).numpy())
    return np.concatenate(out)


def evaluate(model, ck, data, dev, n_samples=256, **kw):
    """Generate with the held-out label distribution and compare to held-out motions."""
    _, te = subject_split(data["subjects"])
    real = data["motions"][te]
    rng = np.random.default_rng(0)
    labels = data["labels"][te][rng.choice(len(te), min(n_samples, len(te)), replace=False)]
    names = [str(n) for n in data["joint_names"]]
    foot = [names.index(n) for n in ("lfoot", "ltoes", "rfoot", "rtoes")]
    parents = data["parents"].tolist()
    fps = int(data["fps"])
    gen = generate(model, ck, labels, real.shape[1], dev, **kw)
    res = {"generated": metrics.evaluate(gen, real, fps, foot, parents),
           "real_test": {k: v for k, v in metrics.evaluate(real, real, fps, foot, parents).items()}}
    # Floor: real train windows (unseen-subject gap only) drawn with the same label mix and the
    # same count as the generated set, since FID depends on both.
    tr, _ = subject_split(data["subjects"])
    pick = []
    for c, n in zip(*np.unique(labels, return_counts=True)):
        pool = tr[data["labels"][tr] == c]
        if len(pool):
            pick += rng.choice(pool, n, replace=len(pool) < n).tolist()
    res["real_train_vs_test_fid"] = metrics.evaluate(data["motions"][pick], real, fps, foot, parents)["fid"]
    res["n_generated"] = int(len(labels))
    res["n_real_test"] = int(len(te))
    res["test_label_counts"] = {str(data["actions"][c]): int(n) for c, n in zip(*np.unique(labels, return_counts=True))}
    return res


def real_examples(data, per_class: int, seed: int = 0):
    """Held-out ground-truth windows, for side-by-side comparison in the viewer."""
    _, te = subject_split(data["subjects"])
    rng = np.random.default_rng(seed)
    pos, labs = [], []
    for c in range(len(data["actions"])):
        idx = te[data["labels"][te] == c]
        for i in rng.permutation(idx)[:per_class]:
            pos.append(data["motions"][i]); labs.append(c)
    return pos, labs


def export(gen, labels, data, path, fps, real=((), ())):
    actions = [str(a) for a in data["actions"]]
    items = [{"action": actions[l], "source": "generated", "frames": np.round(m, 3).tolist()}
             for m, l in zip(gen, labels)]
    items += [{"action": actions[l], "source": "real (held-out)", "frames": np.round(m, 3).tolist()}
              for m, l in zip(*real)]
    js = {"fps": fps, "joint_names": [str(n) for n in data["joint_names"]],
          "parents": data["parents"].tolist(), "motions": items}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(js, separators=(",", ":")))
    print(f"wrote {len(gen)} motions -> {path}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--n-samples", type=int, default=256)
    ap.add_argument("--export")
    ap.add_argument("--export-per-class", type=int, default=3)
    ap.add_argument("--real-per-class", type=int, default=1)
    ap.add_argument("--frames", type=int, default=0, help="0 = training window length (the maximum)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.ddim_steps < 1:
        ap.error("--ddim-steps must be >= 1")
    dev = pick_device(a.device)
    model, ck, data = load_model(a.ckpt, dev)
    max_frames = data["motions"].shape[1]  # positional table covers the training window only
    if not 0 <= a.frames <= max_frames:
        ap.error(f"--frames must be between 1 and {max_frames} (0 = {max_frames})")
    kw = dict(guidance=a.guidance, ddim_steps=a.ddim_steps, seed=a.seed)
    if a.eval:
        res = evaluate(model, ck, data, dev, a.n_samples, **kw)
        res.update(step=ck["step"], guidance=a.guidance, ddim_steps=a.ddim_steps, seed=a.seed)
        print(json.dumps(res, indent=2))
        out = Path(a.ckpt).parent / f"eval_step{ck['step']}_g{a.guidance:g}_s{a.seed}.json"
        out.write_text(json.dumps(res, indent=2))
    if a.export:
        labels = np.repeat(np.arange(len(data["actions"])), a.export_per_class)
        n = a.frames or data["motions"].shape[1]
        gen = generate(model, ck, labels, n, dev, **kw)
        export(gen, labels, data, a.export, int(data["fps"]),
               real_examples(data, a.real_per_class, a.seed))


if __name__ == "__main__":
    main()
