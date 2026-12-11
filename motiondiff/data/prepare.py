"""Download CMU MoCap ASF/AMC trials, label them, and build training windows.

Usage:
    python -m motiondiff.data.prepare --max-per-class 3          # tiny smoke set
    python -m motiondiff.data.prepare --max-per-class 120        # full overnight set

Output: data/processed/cmu_actions.npz with
    motions (N, T, J, 3) canonicalised joint positions (metres, Y-up)
    labels (N,), subjects (N,), joint_names, parents, actions
"""
from __future__ import annotations

import argparse
import csv
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

from .asfamc import forward_kinematics, parse_amc, parse_asf

BASE_URL = "http://mocap.cs.cmu.edu/subjects"
ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "cmu_index.csv"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

DROP = {"lhand", "rhand", "lfingers", "rfingers", "lthumb", "rthumb"}
FOOT_JOINTS = ("lfoot", "ltoes", "rfoot", "rtoes")

# Keyword rules applied to the CMU trial description. A trial is kept only if
# exactly one action matches, so mixed trials ("jumping jacks, jog") are dropped.
ACTIONS: dict[str, tuple[str, str | None]] = {
    "walk": (r"\bwalk", r"uneven|ladder|obstacle|navigate|wander|stairs|step over|\(2 subjects"),
    "run": (r"\b(run|jog)", r"jumping jacks"),
    "jump": (r"\b(jump|hop|leap)", r"jumping jacks|jump down|playground|grab|onto|climb|ledge|kick"),
    "dance": (r"\bdance|salsa|charleston|lambada|indian dance", r"\(2 subjects"),
    "box": (r"\b(boxing|punch)", None),
    "basketball": (r"basketball", None),
    "sit_stand": (r"\bsit\b.*stand up|\bstand up", r"\(2 subjects"),
}
ACTION_NAMES = list(ACTIONS)


def label_for(desc: str) -> int | None:
    d = desc.lower()
    hits = [i for i, (pat, neg) in enumerate(ACTIONS.values())
            if re.search(pat, d) and not (neg and re.search(neg, d))]
    return hits[0] if len(hits) == 1 else None


def select_trials(max_per_class: int, seed: int = 0) -> list[tuple[int, int, int, int]]:
    """Return (subject, trial, fps, label) spread across subjects."""
    per: dict[int, list] = {i: [] for i in range(len(ACTIONS))}
    with open(INDEX) as f:
        for r in csv.DictReader(f):
            lab = label_for(r["description"])
            if lab is not None:
                per[lab].append((int(r["subject"]), int(r["trial"]), int(r["fps"]), lab))
    rng = np.random.default_rng(seed)
    out = []
    for lab, items in per.items():
        # round-robin over subjects so each class is not one person
        by_subj: dict[int, list] = {}
        for it in items:
            by_subj.setdefault(it[0], []).append(it)
        subs = list(by_subj)
        rng.shuffle(subs)
        picked, k = [], 0
        while len(picked) < max_per_class and any(by_subj.values()):
            s = subs[k % len(subs)]
            if by_subj[s]:
                picked.append(by_subj[s].pop(0))
            k += 1
        out += picked
    return out


def fetch(rel: str) -> Path:
    path = RAW / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        for attempt in range(3):  # a stalled connection must not hang the overnight run
            try:
                with urllib.request.urlopen(f"{BASE_URL}/{rel}", timeout=60) as r:
                    tmp.write_bytes(r.read())
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))
        tmp.rename(path)
        time.sleep(0.2)  # be polite to the CMU server
    return path


def canonicalize(pos: np.ndarray, names: list[str]) -> np.ndarray:
    """Floor at y=0, start root at x=z=0, initial facing direction +Z."""
    pos = pos.copy()
    feet = [names.index(n) for n in FOOT_JOINTS]
    pos[..., 1] -= pos[:, feet, 1].min()
    pos[..., [0, 2]] -= pos[0, 0, [0, 2]]
    # ASF joint positions are bone *end* points: "lfemur" is the knee, "lhipjoint" the hip.
    # Using knees would tie the facing estimate to the stride phase.
    hips = ("lhipjoint", "rhipjoint") if "lhipjoint" in names else ("lfemur", "rfemur")
    l, r = pos[0, names.index(hips[0])], pos[0, names.index(hips[1])]
    across = l - r  # points to the subject's left
    fwd = np.array([-across[2], 0.0, across[0]])  # up x across
    ang = np.arctan2(fwd[0], fwd[2])  # rotate fwd onto +Z
    c, s = np.cos(-ang), np.sin(-ang)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return pos @ R.T


def windows(pos: np.ndarray, length: int, stride: int) -> list[np.ndarray]:
    return [pos[i:i + length] for i in range(0, len(pos) - length + 1, stride)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-class", type=int, default=120)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--stride-seconds", type=float, default=0.5)
    ap.add_argument("--out", default=str(OUT / "cmu_actions.npz"))
    a = ap.parse_args(argv)
    T = int(a.fps * a.seconds)
    trials = select_trials(a.max_per_class)
    print(f"{len(trials)} trials selected")
    motions, labels, subjects = [], [], []
    names = parents = None
    for i, (s, t, fps, lab) in enumerate(trials):
        try:
            skel = parse_asf(fetch(f"{s:02d}/{s:02d}.asf").read_text(errors="ignore"))
            frames = parse_amc(fetch(f"{s:02d}/{s:02d}_{t:02d}.amc").read_text(errors="ignore"))
        except Exception as e:  # missing files exist in the index
            print(f"skip {s}_{t}: {e}")
            continue
        frames = frames[:: max(1, round(fps / a.fps))]
        pos = forward_kinematics(skel, frames)
        keep = [j for j, n in enumerate(skel.names) if n not in DROP]
        knames = [skel.names[j] for j in keep]
        if names is None:
            names = knames
            remap = {j: k for k, j in enumerate(keep)}
            parents = [-1 if p < 0 else remap[p] for p in np.array(skel.parents)[keep]]
        pos = pos[:, keep]
        for w in windows(pos, T, int(a.fps * a.stride_seconds)):
            motions.append(canonicalize(w, names).astype(np.float32))
            labels.append(lab)
            subjects.append(s)
        print(f"[{i + 1}/{len(trials)}] {s:02d}_{t:02d} {ACTION_NAMES[lab]} frames={len(pos)}")
    if not motions:
        raise SystemExit("no trials could be loaded (network down?); nothing saved")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, motions=np.stack(motions), labels=np.array(labels),
                        subjects=np.array(subjects), joint_names=np.array(names),
                        parents=np.array(parents), actions=np.array(ACTION_NAMES), fps=a.fps)
    print(f"saved {len(motions)} windows -> {a.out}")
    for i, n in enumerate(ACTION_NAMES):
        print(f"  {n:12s} {sum(l == i for l in labels)}")


if __name__ == "__main__":
    main()
