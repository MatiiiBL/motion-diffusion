import numpy as np
import torch

from motiondiff import metrics
from motiondiff.data.asfamc import euler, forward_kinematics, parse_amc, parse_asf
from motiondiff.data.prepare import ACTION_NAMES, canonicalize, label_for, windows
from motiondiff.dataset import MotionDataset, subject_split
from motiondiff.diffusion import Diffusion
from motiondiff.model import MotionDenoiser
from motiondiff.representation import from_features, to_features

ASF = """:version 1.10
:units
  length 0.45
:root
   order TX TY TZ RX RY RZ
   axis XYZ
   position 0 0 0
   orientation 0 0 0
:bonedata
  begin
     id 1
     name lfemur
     direction 0 -1 0
     length 10
     axis 0 0 0 XYZ
    dof rx ry rz
  end
  begin
     id 2
     name ltibia
     direction 0 -1 0
     length 10
     axis 0 0 0 XYZ
    dof rx
  end
:hierarchy
  begin
    root lfemur
    lfemur ltibia
  end
"""
AMC = """:FULLY-SPECIFIED
:DEGREES
1
root 0 20 0 0 0 0
lfemur 0 0 0
ltibia 0
2
root 0 20 0 0 0 0
lfemur 90 0 0
ltibia 0
"""


def test_euler_is_rotation():
    R = euler({"x": 30, "y": -40, "z": 75})
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0)


def test_fk_toy_chain():
    skel = parse_asf(ASF)
    assert skel.names == ["root", "lfemur", "ltibia"] and skel.parents == [-1, 0, 1]
    pos = forward_kinematics(skel, parse_amc(AMC))
    u = 0.0254 / 0.45
    assert np.allclose(pos[0, 2], [0, 0, 0], atol=1e-9)  # leg straight down from y=20 units
    # rx=+90 rotates the -Y bone onto -Z (right-hand rule about X)
    assert np.allclose(pos[1, 1], [0, 20 * u, -10 * u], atol=1e-9)
    bone = np.linalg.norm(pos[:, 2] - pos[:, 1], axis=-1)
    assert np.allclose(bone, 10 * u)


def test_labels():
    assert ACTION_NAMES[label_for("walk")] == "walk"
    assert ACTION_NAMES[label_for("run/jog, veer left")] == "run"
    assert label_for("jumping jacks, side twists, squats, jog") is None
    assert label_for("walk on uneven terrain") is None
    assert ACTION_NAMES[label_for("boxing")] == "box"


def _fake_pos(T=20, J=25):
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(T, J, 3)) * 0.1
    pos[..., 1] += 1.0
    return pos


NAMES = ["root", "lfemur", "rfemur", "lfoot", "ltoes", "rfoot", "rtoes"]


def test_canonicalize_faces_plus_z():
    pos = _fake_pos(J=len(NAMES))
    pos[:, 1] = [0.1, 1, 0]  # left hip at +x  => facing +z already
    pos[:, 2] = [-0.1, 1, 0]
    ang = 1.0
    R = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    out = canonicalize(pos @ R.T + [3, 0, -2], NAMES)
    assert np.allclose(out[0, 0, [0, 2]], 0, atol=1e-9)
    across = out[0, 1] - out[0, 2]
    assert across[0] > 0 and abs(across[2]) < 1e-9
    assert np.isclose(out[:, 3:, 1].min(), 0)


def test_windows():
    assert len(windows(np.zeros((100, 3, 3)), 60, 10)) == 5


def test_feature_roundtrip():
    pos = torch.randn(2, 10, 25, 3)
    assert torch.allclose(from_features(to_features(pos)), pos, atol=1e-6)


def _fake_data(n=12):
    names = ["root", "lfemur", "rfemur", "lfoot", "ltoes", "rfoot", "rtoes", "lowerback"]
    rng = np.random.default_rng(0)
    return {"motions": rng.normal(size=(n, 16, len(names), 3)).astype(np.float32),
            "labels": np.arange(n) % 3, "subjects": np.arange(n) % 6,
            "joint_names": np.array(names), "parents": np.array([-1, 0, 0, 1, 3, 2, 5, 0]),
            "actions": np.array(["a", "b", "c"]), "fps": 20}


def test_subject_split_disjoint():
    s = np.array([1, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    tr, te = subject_split(s)
    assert set(s[tr]).isdisjoint(set(s[te])) and len(te) > 0


def test_dataset_mirror_shapes():
    d = _fake_data()
    ds = MotionDataset(d, np.arange(12), mirror=True)
    names = list(d["joint_names"])
    assert names[ds.mirror_perm[names.index("lfoot")]] == "rfoot"
    x, y = ds[0]
    assert x.shape == (16, 24)


def test_model_and_sampler_shapes():
    torch.manual_seed(0)
    m = MotionDenoiser(24, 3, max_len=16, d_model=32, n_layers=1, n_heads=2).eval()
    x = torch.randn(4, 16, 24)
    t = torch.randint(0, 1000, (4,))
    assert m(x, t, torch.tensor([0, 1, 2, 3])).shape == x.shape  # 3 = null label
    out = Diffusion().sample(m, torch.tensor([0, 1]), (2, 16, 24), guidance=2.0, ddim_steps=5)
    assert out.shape == (2, 16, 24) and torch.isfinite(out).all()


def test_overfit_tiny_batch():
    """The denoiser should be able to fit one batch (sanity check of the training signal)."""
    torch.manual_seed(0)
    m = MotionDenoiser(24, 3, max_len=16, d_model=64, n_layers=2, n_heads=2, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    diff = Diffusion()
    x0 = torch.randn(8, 16, 24)
    y = torch.arange(8) % 3
    t = torch.full((8,), 100)
    noise = torch.randn_like(x0)
    first = None
    for _ in range(150):
        loss = ((m(diff.q_sample(x0, t, noise), t, y) - x0) ** 2).mean()
        first = first or loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.2 * first


def test_metrics_basic():
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(20, 16, 7, 3))
    feet = [3, 4, 5, 6]
    parents = [-1, 0, 0, 1, 3, 2, 5]
    res = metrics.evaluate(pos, pos, 20, feet, parents)
    assert abs(res["fid"]) < 1e-3
    static = np.zeros((4, 16, 7, 3))
    assert metrics.foot_skating(static, feet, 20) == 0.0
    assert metrics.jitter(static, 20) == 0.0
    sliding = static.copy()
    sliding[:, :, :, 0] = np.arange(16)[None, :, None] * 0.05  # 1 m/s at 20 fps, on the floor
    assert np.isclose(metrics.foot_skating(sliding, feet, 20), 1.0)
