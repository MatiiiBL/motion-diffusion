"""Simple, dependency-free motion quality metrics.

* ``fid``: Frechet distance between hand-crafted motion features (joint
  velocity/height statistics). Not comparable to published HumanML3D FIDs,
  which use a learned encoder; it is a relative measure between our models.
* ``diversity``: mean pairwise feature distance between random sample pairs.
* ``foot_skating``: mean horizontal foot speed while the foot is in contact
  (height < 5 cm), in m/s; lower is better (GT is the reference).
* ``jitter``: mean joint acceleration magnitude, m/s^2.
* ``bone_length_std``: std of bone lengths over time (m); positions-based
  generators can stretch limbs, real motion gives ~0.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg


def motion_features(pos: np.ndarray, fps: int) -> np.ndarray:
    """pos (N, T, J, 3) -> (N, F) descriptor."""
    rel = pos - pos[:, :, :1]
    vel = np.diff(pos, axis=1) * fps
    speed = np.linalg.norm(vel, axis=-1)  # N, T-1, J
    root_v = np.linalg.norm(vel[:, :, 0, [0, 2]], axis=-1)
    spread = np.linalg.norm(rel.std(1), axis=-1)  # N, J: how much each joint moves vs root
    return np.concatenate([
        rel[..., 1].mean(1), spread,
        speed.mean(1), speed.std(1),
        pos[:, :, 0, 1].mean(1, keepdims=True), pos[:, :, 0, 1].std(1, keepdims=True),
        root_v.mean(1, keepdims=True),
    ], axis=1)


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    mu1, mu2 = a.mean(0), b.mean(0)
    eye = np.eye(a.shape[1]) * 1e-6
    s1, s2 = np.cov(a, rowvar=False) + eye, np.cov(b, rowvar=False) + eye
    covmean = np.real(linalg.sqrtm(s1 @ s2))
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def diversity(feats: np.ndarray, pairs: int = 300, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(feats), (2, pairs))
    return float(np.linalg.norm(feats[i] - feats[j], axis=1).mean())


def foot_skating(pos: np.ndarray, foot_idx: list[int], fps: int, thresh: float = 0.05) -> float:
    feet = pos[:, :, foot_idx]
    h_speed = np.linalg.norm(np.diff(feet[..., [0, 2]], axis=1), axis=-1) * fps
    contact = (feet[:, 1:, :, 1] < thresh) & (feet[:, :-1, :, 1] < thresh)
    return float(h_speed[contact].mean()) if contact.any() else 0.0


def jitter(pos: np.ndarray, fps: int) -> float:
    acc = np.diff(pos, n=2, axis=1) * fps * fps
    return float(np.linalg.norm(acc, axis=-1).mean())


def bone_length_std(pos: np.ndarray, parents: list[int]) -> float:
    child = [j for j, p in enumerate(parents) if p >= 0]
    par = [parents[j] for j in child]
    L = np.linalg.norm(pos[:, :, child] - pos[:, :, par], axis=-1)
    return float(L.std(axis=1).mean())


def evaluate(gen: np.ndarray, real: np.ndarray, fps: int, foot_idx, parents, norm=None) -> dict:
    fg, fr = motion_features(gen, fps), motion_features(real, fps)
    if norm is None:
        norm = (fr.mean(0), fr.std(0) + 1e-6)
    fg, fr = (fg - norm[0]) / norm[1], (fr - norm[0]) / norm[1]
    return {
        "fid": frechet(fg, fr),
        "diversity": diversity(fg),
        "foot_skating": foot_skating(gen, foot_idx, fps),
        "jitter": jitter(gen, fps),
        "bone_length_std": bone_length_std(gen, parents),
    }
