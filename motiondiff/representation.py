"""Motion <-> feature vectors.

A motion is (T, J, 3) joint positions, canonicalised so frame 0 starts at the
origin facing +Z. Features per frame are the absolute root position (3) and the
other joints relative to the root (3 * (J - 1)); MDM-style, the network
predicts these directly, so positions are always recoverable without IK.
"""
from __future__ import annotations

import torch


def to_features(pos: torch.Tensor) -> torch.Tensor:
    root = pos[..., :1, :]
    rel = pos[..., 1:, :] - root
    return torch.cat([root, rel], dim=-2).flatten(-2)


def from_features(feat: torch.Tensor) -> torch.Tensor:
    x = feat.unflatten(-1, (-1, 3))
    root = x[..., :1, :]
    return torch.cat([root, x[..., 1:, :] + root], dim=-2)
