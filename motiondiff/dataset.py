from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .representation import to_features


def load_npz(path: str | Path) -> dict:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def subject_split(subjects: np.ndarray, test_frac: float = 0.15, seed: int = 0):
    """Hold out whole subjects so test motions come from unseen people."""
    subs = np.unique(subjects)
    rng = np.random.default_rng(seed)
    rng.shuffle(subs)
    n_test = max(1, int(round(len(subs) * test_frac))) if len(subs) > 1 else 0
    test = set(subs[:n_test].tolist())
    is_test = np.array([s in test for s in subjects])
    return np.where(~is_test)[0], np.where(is_test)[0]


class MotionDataset(Dataset):
    def __init__(self, data: dict, idx: np.ndarray, mean=None, std=None, mirror: bool = False):
        self.pos = torch.from_numpy(data["motions"][idx]).float()
        self.labels = torch.from_numpy(data["labels"][idx]).long()
        feats = to_features(self.pos)
        if mean is None:
            mean = feats.mean(dim=(0, 1))
            std = feats.std(dim=(0, 1)).clamp_min(1e-2)
        self.mean, self.std = mean, std
        self.feats = (feats - mean) / std
        self.mirror = mirror
        names = [str(n) for n in data["joint_names"]]
        self.mirror_perm = torch.tensor([names.index(_swap_lr(n)) for n in names])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self.mirror and torch.rand(()) < 0.5:
            p = self.pos[i][:, self.mirror_perm].clone()
            p[..., 0] = -p[..., 0]
            return (to_features(p) - self.mean) / self.std, self.labels[i]
        return self.feats[i], self.labels[i]

    def class_weights(self, n_classes: int) -> torch.Tensor:
        counts = torch.bincount(self.labels, minlength=n_classes).float().clamp_min(1)
        return (1.0 / counts)[self.labels]


def _swap_lr(name: str) -> str:
    if name.startswith("l") and name not in ("lowerback", "lowerneck"):
        return "r" + name[1:]
    if name.startswith("r") and name != "root":
        return "l" + name[1:]
    return name
