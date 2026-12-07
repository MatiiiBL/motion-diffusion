"""Tests for diffusion maths, dataset augmentation, and a tiny CPU train -> resume ->
sample smoke run on synthetic data (a few seconds, no downloads)."""
import json
import shutil

import numpy as np
import pytest
import torch

from motiondiff import sample, train
from motiondiff.dataset import MotionDataset, _swap_lr
from motiondiff.diffusion import Diffusion, cosine_alphas_cumprod
from motiondiff.representation import to_features

NAMES = ["root", "lfemur", "rfemur", "lfoot", "ltoes", "rfoot", "rtoes", "lowerback"]
PARENTS = [-1, 0, 0, 1, 3, 2, 5, 0]


def _data(n=24, T=8, n_subjects=8, n_actions=3, seed=0):
    rng = np.random.default_rng(seed)
    return {"motions": rng.normal(size=(n, T, len(NAMES), 3)).astype(np.float32),
            "labels": np.arange(n) % n_actions, "subjects": np.arange(n) % n_subjects,
            "joint_names": np.array(NAMES), "parents": np.array(PARENTS),
            "actions": np.array(["walk", "run", "jump"][:n_actions]), "fps": np.array(20)}


# ---------------------------------------------------------------- diffusion

def test_cosine_schedule_monotone_in_unit_interval():
    ac = cosine_alphas_cumprod(1000)
    assert ac.shape == (1000,)
    assert torch.all(ac[1:] < ac[:-1])
    assert 0.99 < ac[0] <= 1 and 0 < ac[-1] < 1e-3


class _ConstX0(torch.nn.Module):
    """Oracle denoiser: always predicts the same clean motion."""
    n_actions = 3

    def __init__(self, x0):
        super().__init__()
        self.x0, self.calls = x0, []

    def forward(self, x, t, y):
        self.calls.append(y.clone())
        return self.x0.expand_as(x)


def test_ddim_with_oracle_returns_its_prediction():
    x0 = torch.randn(1, 6, 4)
    out = Diffusion().sample(_ConstX0(x0), torch.tensor([0, 2]), (2, 6, 4), guidance=1.0,
                             ddim_steps=7, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(out, x0.expand(2, 6, 4), atol=1e-5)


def test_ddim_update_matches_closed_form():
    """Check the x_t -> x_{t_prev} step itself, not just the final x0 prediction."""
    x0 = torch.randn(1, 6, 4)
    seen = []

    class M(_ConstX0):
        def forward(self, x, t, y):
            seen.append((x.clone(), int(t[0])))
            return self.x0.expand_as(x)

    d = Diffusion()
    d.sample(M(x0), torch.tensor([0]), (1, 6, 4), 1.0, 3, torch.Generator().manual_seed(1))
    xT = torch.randn((1, 6, 4), generator=torch.Generator().manual_seed(1))
    (x_a, t_a), (x_b, t_b), _ = seen
    assert torch.equal(x_a, xT) and (t_a, t_b) == (999, 500)
    a, a_prev = d.ac[t_a], d.ac[t_b]
    eps = (xT - a.sqrt() * x0) / (1 - a).sqrt()
    assert torch.allclose(x_b, a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps, atol=1e-5)


def test_ddim_sampling_is_reproducible_with_generator():
    m = _ConstX0(torch.zeros(1, 6, 4))
    m.forward = lambda x, t, y: 0.5 * x  # depends on x, so the noise matters
    d = Diffusion()
    a = d.sample(m, torch.tensor([0]), (1, 6, 4), 1.0, 5, torch.Generator().manual_seed(3))
    b = d.sample(m, torch.tensor([0]), (1, 6, 4), 1.0, 5, torch.Generator().manual_seed(3))
    c = d.sample(m, torch.tensor([0]), (1, 6, 4), 1.0, 5, torch.Generator().manual_seed(4))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_classifier_free_guidance_formula_and_null_label():
    class M(torch.nn.Module):
        n_actions = 3

        def forward(self, x, t, y):  # conditional output = label, null output = -1
            v = torch.where(y == self.n_actions, -1.0, y.float())
            return v.view(-1, 1, 1).expand_as(x)

    d, x, t, y = Diffusion(), torch.zeros(2, 4, 5), torch.tensor([10, 10]), torch.tensor([0, 2])
    assert torch.equal(d.predict_x0(M(), x, t, y, 1.0)[:, 0, 0], torch.tensor([0.0, 2.0]))
    # unc + w * (cond - unc) with unc = -1
    assert torch.allclose(d.predict_x0(M(), x, t, y, 3.0)[:, 0, 0], torch.tensor([2.0, 8.0]))


def test_q_sample_marginal_variance():
    d = Diffusion()
    x0 = torch.ones(4000, 1, 1)
    t = torch.full((4000,), 500)
    xt = d.q_sample(x0, t, torch.randn_like(x0))
    a = d.ac[500]
    assert abs(xt.mean() - a.sqrt()) < 0.05 and abs(xt.var() - (1 - a)) < 0.05


# ---------------------------------------------------------------- dataset

def test_swap_lr_names():
    assert [_swap_lr(n) for n in ["lfemur", "rtoes", "root", "lowerback", "lowerneck",
                                  "upperback", "head", "rhumerus"]] == \
        ["rfemur", "ltoes", "root", "lowerback", "lowerneck", "upperback", "head", "lhumerus"]


def test_mirror_is_reflection_and_involution(monkeypatch):
    d = _data()
    ds = MotionDataset(d, np.arange(len(d["labels"])), mirror=True)
    monkeypatch.setattr(torch, "rand", lambda *a, **k: torch.tensor(0.0))  # always mirror
    x, _ = ds[0]
    pos = torch.from_numpy(d["motions"][0])
    expect = pos[:, ds.mirror_perm].clone()
    expect[..., 0] *= -1
    assert torch.allclose(x * ds.std + ds.mean, to_features(expect), atol=1e-5)
    assert torch.equal(ds.mirror_perm[ds.mirror_perm], torch.arange(len(NAMES)))


def test_dataset_reuses_given_normalisation():
    d = _data()
    tr = MotionDataset(d, np.arange(12))
    te = MotionDataset(d, np.arange(12, 24), mean=tr.mean, std=tr.std)
    assert te.mean is tr.mean and te.std is tr.std
    assert torch.allclose(tr.feats.mean(dim=(0, 1)), torch.zeros_like(tr.mean), atol=1e-5)


def test_class_weights_balance_classes():
    d = _data()
    d["labels"] = np.array([0] * 18 + [1] * 4 + [2] * 2)
    w = MotionDataset(d, np.arange(24)).class_weights(4)  # class 3 absent is fine
    per_class = torch.zeros(3).index_add_(0, torch.from_numpy(d["labels"]), w)
    assert torch.allclose(per_class, torch.ones(3))


# ---------------------------------------------------------------- training losses

def test_geometric_losses_zero_on_perfect_prediction_and_penalise_foot_slide():
    T, J = 6, len(NAMES)
    pos = torch.zeros(1, T, J, 3)
    pos[..., 1] = 1.0
    feet = [3, 4, 5, 6]
    pos[:, :, feet, 1] = 0.0  # feet planted on the floor
    feats = to_features(pos)
    mean, std = torch.zeros(feats.shape[-1]), torch.ones(feats.shape[-1])
    vel, foot = train.geometric_losses(feats, feats, mean, std, feet)
    assert vel == 0 and foot == 0
    sliding = pos.clone()
    sliding[:, :, 3, 0] = torch.arange(T) * 0.1  # left foot slides while in contact
    vel, foot = train.geometric_losses(to_features(sliding), feats, mean, std, feet)
    assert vel > 0 and torch.isclose(foot, torch.tensor(0.01 / 4))  # 1 of 4 feet moves 0.1/frame


# ---------------------------------------------------------------- train/sample smoke

TINY = ["--d-model", "16", "--layers", "1", "--heads", "2", "--batch", "4",
        "--device", "cpu", "--log-every", "1", "--save-every", "2"]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("run")
    npz = tmp / "data.npz"
    np.savez(npz, **_data())
    run = tmp / "run"
    train.main(["--data", str(npz), "--run", str(run), "--steps", "3", *TINY])
    return npz, run


def test_train_writes_checkpoint_and_log(trained):
    npz, run = trained
    ck = torch.load(run / "last.pt", weights_only=False)
    assert ck["step"] == 3 and ck["actions"] == ["walk", "run", "jump"]
    assert ck["mean"].shape == (len(NAMES) * 3,) and torch.all(ck["std"] > 0)
    log = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [1, 2, 3]
    assert all(np.isfinite(r["loss"]) for r in log)


def test_train_resumes_from_last_checkpoint(trained, tmp_path, capsys):
    npz, run = trained
    run = shutil.copytree(run, tmp_path / "run")  # keep the shared fixture at step 3
    before = torch.load(run / "last.pt", weights_only=False)
    train.main(["--data", str(npz), "--run", str(run), "--steps", "5", *TINY])
    assert "resumed from step 3" in capsys.readouterr().out
    after = torch.load(run / "last.pt", weights_only=False)
    assert after["step"] == 5
    assert torch.equal(after["mean"], before["mean"])  # same train split -> same stats
    steps = [json.loads(l)["step"] for l in (run / "log.jsonl").read_text().splitlines()]
    assert steps == [1, 2, 3, 4, 5]


def test_load_model_uses_ema_weights(trained):
    npz, run = trained
    ema, ck, data = sample.load_model(str(run / "last.pt"), torch.device("cpu"))
    raw, _, _ = sample.load_model(str(run / "last.pt"), torch.device("cpu"), use_ema=False)
    assert not ema.training
    for k, v in ema.state_dict().items():
        assert torch.equal(v, ck["ema"]["module." + k])
    assert any(not torch.equal(v, raw.state_dict()[k]) for k, v in ema.state_dict().items())


def test_sample_eval_and_export(trained, tmp_path):
    npz, run = trained
    out = tmp_path / "web" / "motions.json"
    sample.main(["--ckpt", str(run / "last.pt"), "--device", "cpu", "--ddim-steps", "3",
                 "--eval", "--n-samples", "8", "--export", str(out), "--export-per-class", "2"])
    ck = torch.load(run / "last.pt", weights_only=False)
    (res_path,) = run.glob(f"eval_step{ck['step']}*.json")
    res = json.loads(res_path.read_text())
    assert set(res) >= {"generated", "real_test", "real_train_vs_test_fid", "step"}
    assert abs(res["real_test"]["fid"]) < 1e-3

    js = json.loads(out.read_text())
    assert js["fps"] == 20 and js["joint_names"] == NAMES and js["parents"] == PARENTS
    gen = [m for m in js["motions"] if m["source"] == "generated"]
    real = [m for m in js["motions"] if m["source"] != "generated"]
    assert [m["action"] for m in gen] == ["walk", "walk", "run", "run", "jump", "jump"]
    assert len(real) == 3  # one held-out example per class (each class has test subjects)
    assert np.array(gen[0]["frames"]).shape == (8, len(NAMES), 3)


def test_logged_throughput_counts_steps_actually_run(tmp_path, monkeypatch):
    """A log line after fewer than --log-every steps must not overstate it/s."""
    npz = tmp_path / "data.npz"
    np.savez(npz, **_data())
    clock = iter(range(1000))
    monkeypatch.setattr(train.time, "time", lambda: float(next(clock)))  # +1 s per call
    run = tmp_path / "run"
    train.main(["--data", str(npz), "--run", str(run), "--steps", "3",
                *TINY[:-4], "--log-every", "100"])
    (rec,) = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    assert rec["step"] == 3 and rec["it_s"] == 3.0  # 3 steps in 1 fake second, not 100


@pytest.mark.parametrize("args", [["--ddim-steps", "0"], ["--frames", "9"], ["--frames", "-1"]])
def test_sample_rejects_invalid_lengths(trained, tmp_path, args, capsys):
    """Previously --ddim-steps 0 returned raw noise and --frames > window crashed in the model."""
    npz, run = trained
    with pytest.raises(SystemExit):
        sample.main(["--ckpt", str(run / "last.pt"), "--device", "cpu",
                     "--export", str(tmp_path / "m.json"), *args])
    assert "must be" in capsys.readouterr().err
    with pytest.raises(ValueError):
        Diffusion().sample(_ConstX0(torch.zeros(1, 2, 2)), torch.tensor([0]), (1, 2, 2), ddim_steps=0)


def test_lr_schedule_reaches_peak_on_short_runs():
    for total in (40, 100, 2000, 150_000):
        peak = max(train.lr_scale(s, total) for s in range(total))
        assert peak > 0.9, (total, peak)  # was 0.011 at 40 steps with a fixed 1000-step warmup
        assert train.lr_scale(total - 1, total) < 0.01
    # long runs keep the original 1000-step warmup
    assert np.isclose(train.lr_scale(499, 150_000), 0.5, atol=1e-3)
