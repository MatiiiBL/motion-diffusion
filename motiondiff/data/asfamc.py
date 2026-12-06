"""Minimal ASF/AMC (Acclaim) parser + forward kinematics for CMU MoCap.

Conventions follow the ASF spec: each bone has a fixed local frame C given by
its ``axis`` Euler angles; the per-frame AMC rotation M is applied in that
frame, so the bone's world rotation is ``R_parent @ C @ M @ C^-1`` and its end
point is ``p_parent + length * R @ direction``. Output is metres, Y-up.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

# ASF default "length 0.45" means 1 unit = 1/0.45 inch.
UNIT_TO_METRES = 0.0254 / 0.45


def _rot(axis: str, deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler(angles: dict[str, float], order: str = "XYZ") -> np.ndarray:
    """Rotation applying axes in ``order`` (XYZ -> Rz @ Ry @ Rx)."""
    R = np.eye(3)
    for ax in order.lower():
        R = _rot(ax, angles.get(ax, 0.0)) @ R
    return R


@dataclass
class Bone:
    name: str
    direction: np.ndarray
    length: float
    C: np.ndarray
    dofs: list[str] = field(default_factory=list)
    parent: str | None = None


@dataclass
class Skeleton:
    bones: dict[str, Bone]
    root_order: list[str]
    root_C: np.ndarray
    names: list[str]  # joint order: "root" then bones in ASF order

    @property
    def parents(self) -> list[int]:
        idx = {n: i for i, n in enumerate(self.names)}
        return [-1] + [idx[self.bones[n].parent] for n in self.names[1:]]


def parse_asf(text: str) -> Skeleton:
    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]
    bones: dict[str, Bone] = {}
    names = ["root"]
    root_order = ["tx", "ty", "tz", "rx", "ry", "rz"]
    root_C = np.eye(3)
    section, cur = None, None
    for line in lines:
        if line.startswith(":"):
            section = line.split()[0]
            continue
        tok = line.split()
        if section == ":root":
            if tok[0] == "order":
                root_order = [t.lower() for t in tok[1:]]
            elif tok[0] == "orientation":
                root_C = euler(dict(zip("xyz", map(float, tok[1:4]))))
        elif section == ":bonedata":
            if tok[0] == "begin":
                cur = {}
            elif tok[0] == "end":
                b = Bone(
                    name=cur["name"],
                    direction=np.array(cur["direction"]),
                    length=cur["length"] * UNIT_TO_METRES,
                    C=euler(dict(zip("xyz", cur["axis"][:3])), cur["axis_order"]),
                    dofs=cur.get("dof", []),
                )
                bones[b.name] = b
                names.append(b.name)
            elif tok[0] == "name":
                cur["name"] = tok[1]
            elif tok[0] == "direction":
                cur["direction"] = list(map(float, tok[1:4]))
            elif tok[0] == "length":
                cur["length"] = float(tok[1])
            elif tok[0] == "axis":
                cur["axis"] = list(map(float, tok[1:4]))
                cur["axis_order"] = tok[4] if len(tok) > 4 else "XYZ"
            elif tok[0] == "dof":
                cur["dof"] = [t.lower() for t in tok[1:]]
        elif section == ":hierarchy":
            if tok[0] in ("begin", "end"):
                continue
            for child in tok[1:]:
                bones[child].parent = tok[0]
    return Skeleton(bones, root_order, root_C, names)


def parse_amc(text: str) -> list[dict[str, list[float]]]:
    frames: list[dict[str, list[float]]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line[0] in "#:":
            continue
        tok = line.split()
        if len(tok) == 1 and tok[0].isdigit():
            frames.append({})
        elif frames:
            frames[-1][tok[0]] = list(map(float, tok[1:]))
    return frames


def forward_kinematics(skel: Skeleton, frames: list[dict[str, list[float]]]) -> np.ndarray:
    """Return joint positions (T, J, 3) in metres, joint order ``skel.names``."""
    T, J = len(frames), len(skel.names)
    out = np.zeros((T, J, 3))
    Cinv = {n: b.C.T for n, b in skel.bones.items()}
    order = skel.names[1:]  # ASF lists parents before children for CMU files
    for t, fr in enumerate(frames):
        rv = dict(zip(skel.root_order, fr["root"]))
        pos = {"root": np.array([rv["tx"], rv["ty"], rv["tz"]]) * UNIT_TO_METRES}
        Mr = euler({k[1]: rv[k] for k in ("rx", "ry", "rz")},
                   "".join(k[1] for k in skel.root_order if k.startswith("r")).upper())
        rot = {"root": skel.root_C @ Mr @ skel.root_C.T}
        for n in order:
            b = skel.bones[n]
            vals = fr.get(n, [])
            M = euler({d[1]: v for d, v in zip(b.dofs, vals)})
            rot[n] = rot[b.parent] @ b.C @ M @ Cinv[n]
            pos[n] = pos[b.parent] + b.length * (rot[n] @ b.direction)
        out[t] = np.stack([pos[n] for n in skel.names])
    return out
