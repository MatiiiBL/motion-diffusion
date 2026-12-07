"""Offline tests for the data pipeline: trial selection, index parsing and prepare.main.

Nothing here touches the network: ``prepare.fetch`` is replaced with a function that
serves synthetic ASF/AMC files from a temp directory.
"""
import csv
from collections import Counter

import numpy as np
import pytest

from motiondiff.data import build_index, prepare

# A toy skeleton with CMU joint names. "lhand" sits in the middle of the bone list so
# dropping it shifts the indices of every later joint (exercises the parent remap).
BONES = [  # name, parent, direction, length
    ("lowerback", "root", "0 1 0", 5),
    ("lhand", "lowerback", "1 0 0", 3),
    ("lfemur", "root", "1 -1 0", 7),
    ("lfoot", "lfemur", "0 -1 0", 10),
    ("ltoes", "lfoot", "0 0 1", 2),
    ("rfemur", "root", "-1 -1 0", 7),
    ("rfoot", "rfemur", "0 -1 0", 10),
    ("rtoes", "rfoot", "0 0 1", 2),
]


def _asf() -> str:
    lines = [":version 1.10", ":units", "  length 0.45", ":root", "   order TX TY TZ RX RY RZ",
             "   axis XYZ", "   position 0 0 0", "   orientation 0 0 0", ":bonedata"]
    for i, (name, _, d, length) in enumerate(BONES, 1):
        lines += ["  begin", f"     id {i}", f"     name {name}", f"     direction {d}",
                  f"     length {length}", "     axis 0 0 0 XYZ", "    dof rx", "  end"]
    lines += [":hierarchy", "  begin"]
    children: dict[str, list[str]] = {}
    for name, parent, _, _ in BONES:
        children.setdefault(parent, []).append(name)
    lines += [f"    {p} {' '.join(c)}" for p, c in children.items()]
    lines += ["  end", ""]
    return "\n".join(lines)


def _amc(n_frames: int) -> str:
    lines = [":FULLY-SPECIFIED", ":DEGREES"]
    for f in range(n_frames):
        # walk along +X in mocap units, slight leg swing
        lines += [str(f + 1), f"root {f * 0.1} 20 0 0 {30 + f * 0.2} 0"]  # turning, never facing +Z
        lines += [f"{name} {10 * np.sin(f / 10) if 'femur' in name else 0}" for name, *_ in BONES]
    return "\n".join(lines) + "\n"


def _write_index(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "trial", "description", "fps", "has_amc"])
        w.writerows(rows)


# ---------------------------------------------------------------- select_trials

def test_select_trials_caps_per_class_and_spreads_subjects(tmp_path, monkeypatch):
    rows = [(s, t, "walk", 120, True) for s in (1, 2, 3) for t in range(1, 6)]
    rows += [(9, t, "boxing", 120, True) for t in range(1, 3)]
    rows += [(9, 10, "walk then run", 120, True)]  # matches two classes -> unlabelled
    _write_index(tmp_path / "idx.csv", rows)
    monkeypatch.setattr(prepare, "INDEX", tmp_path / "idx.csv")

    picked = prepare.select_trials(max_per_class=6)
    walk = [p for p in picked if p[3] == prepare.ACTION_NAMES.index("walk")]
    box = [p for p in picked if p[3] == prepare.ACTION_NAMES.index("box")]
    assert len(walk) == 6 and len(box) == 2  # capped / all available
    assert len(picked) == 8  # the ambiguous trial is not selected
    # round-robin: 6 walk trials over 3 subjects -> exactly 2 each
    assert Counter(p[0] for p in walk) == {1: 2, 2: 2, 3: 2}
    assert len(set(picked)) == len(picked)
    assert prepare.select_trials(6) == picked  # deterministic for a fixed seed


# ---------------------------------------------------------------- build_index.parse

def test_build_index_parse_rows():
    html = (
        "<h1>Subject #7 (walking)</h1><table>"
        "<tr><td>1</td><td>walk</td><td><a>tvd</a></td><td><a>c3d</a></td><td><a>amc</a></td>"
        "<td>120</td><td>Feedback</td></tr>"
        "<tr><td>12</td><td>brisk walk, turn</td><td><a>c3d</a></td><td>60</td><td>Feedback</td></tr>"
        "</table>"
        "<h1>Subject #13</h1><tr><td>2</td><td>boxing</td><td><a>amc</a></td><td>120</td>"
        "<td>Feedback</td></tr>"
    )
    rows = build_index.parse(html)
    assert rows == [(7, 1, "walk", 120, True), (7, 12, "brisk walk, turn", 60, False),
                    (13, 2, "boxing", 120, True)]


# ---------------------------------------------------------------- prepare.main

@pytest.fixture
def fake_cmu(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    for s in (1, 2):
        d = raw / f"{s:02d}"
        d.mkdir(parents=True)
        (d / f"{s:02d}.asf").write_text(_asf())
        (d / f"{s:02d}_01.amc").write_text(_amc(120 + 30 * s))  # 120 fps source
    _write_index(tmp_path / "idx.csv", [(1, 1, "walk", 120, True), (2, 1, "boxing", 120, True),
                                        (3, 1, "walk", 120, True)])  # subject 3 files missing

    def fake_fetch(rel):
        p = raw / rel
        if not p.exists():
            raise FileNotFoundError(rel)
        return p

    monkeypatch.setattr(prepare, "INDEX", tmp_path / "idx.csv")
    monkeypatch.setattr(prepare, "fetch", fake_fetch)
    return tmp_path


def test_prepare_main_offline(fake_cmu, capsys):
    out = fake_cmu / "out.npz"
    prepare.main(["--max-per-class", "5", "--fps", "20", "--seconds", "1",
                  "--stride-seconds", "0.5", "--out", str(out)])
    assert "skip 3_1" in capsys.readouterr().out
    d = np.load(out)

    names = d["joint_names"].tolist()
    assert "lhand" not in names and names[0] == "root" and len(names) == len(BONES)  # 9 - 1
    parents = d["parents"].tolist()
    # parents must point at the same joint *names* as in the ASF hierarchy after the drop
    by_name = {n: p for n, p, *_ in BONES}
    for j, n in enumerate(names[1:], 1):
        assert names[parents[j]] == by_name[n]

    # subject 1: 150 frames @120 -> 25 @20 -> windows of 20, stride 10 -> 1
    # subject 2: 180 frames -> 30 -> 2 windows
    assert d["motions"].shape == (3, 20, len(names), 3)
    assert d["subjects"].tolist() == [1, 2, 2]
    assert [str(d["actions"][l]) for l in d["labels"]] == ["walk", "box", "box"]
    assert int(d["fps"]) == 20

    m = d["motions"]
    feet = [names.index(n) for n in prepare.FOOT_JOINTS]
    assert np.allclose(m[:, :, feet, 1].min(axis=(1, 2)), 0, atol=1e-5)  # floor at y=0
    assert np.allclose(m[:, 0, 0, [0, 2]], 0, atol=1e-5)  # root starts at the origin
    # after canonicalisation the subject faces +Z: left side (lfemur, the knee) on +X,
    # level in Z (both legs swing together in the toy, so knees stand in for hips)
    across = m[:, 0, names.index("lfemur")] - m[:, 0, names.index("rfemur")]
    assert np.all(across[:, 0] > 0) and np.allclose(across[:, 2], 0, atol=1e-5)
    # a window is a contiguous slice: bone lengths stay constant over time
    bone = np.linalg.norm(m[:, :, names.index("lfoot")] - m[:, :, names.index("lfemur")], axis=-1)
    assert np.allclose(bone, 10 * 0.0254 / 0.45, atol=1e-5)


def test_canonicalize_uses_hips_not_knees():
    """Facing must come from the hip joints; the knees (``lfemur`` end points) swing with
    the stride. Regression: a pelvis already facing +Z mid-stride was rotated 63 degrees."""
    names = ["root", "lhipjoint", "lfemur", "lfoot", "ltoes", "rhipjoint", "rfemur", "rfoot", "rtoes"]
    pos = np.zeros((2, len(names), 3))
    pos[:, :, 1] = 0.5
    pos[:, [3, 4, 7, 8], 1] = 0.0
    pos[:, 1] = [0.1, 1.0, 0.0]    # hips level, subject faces +Z already
    pos[:, 5] = [-0.1, 1.0, 0.0]
    pos[:, 2] = [0.1, 0.6, 0.2]    # left knee forward
    pos[:, 6] = [-0.1, 0.6, -0.2]  # right knee back
    out = prepare.canonicalize(pos, names)
    across = out[0, 1] - out[0, 5]
    assert across[0] > 0 and abs(across[2]) < 1e-9
