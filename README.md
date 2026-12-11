# motion-diffusion

[![tests](https://github.com/MatiiiBL/motion-diffusion/actions/workflows/tests.yml/badge.svg)](https://github.com/MatiiiBL/motion-diffusion/actions/workflows/tests.yml)

A compact **action-conditioned human motion diffusion model** (in the spirit of
[MDM, Tevet et al. 2023](https://guytevet.github.io/mdm-page/)) trained on the
**CMU Graphics Lab Motion Capture Database**, with a static **three.js viewer**
that plays generated motions on a skeleton and can be hosted on GitHub Pages.

It runs end to end on a MacBook (PyTorch + Apple MPS): parse raw mocap → train
a 3.35M-parameter transformer denoiser → sample with classifier-free guidance →
evaluate → view in the browser.

> Status: full training run done (night of Dec 9, 2026: 150k steps). All
> pre-registered criteria in [EVAL_PLAN.md](EVAL_PLAN.md) pass; the no-foot-loss
> ablation has not been run yet.

## Why CMU MoCap (dataset and license choice)

| Option | Text labels | Licence / access | Used? |
|---|---|---|---|
| HumanML3D (built on AMASS) | yes | Needs an AMASS account and per-sub-dataset licences; no redistribution | no |
| KIT-ML (KIT and CMU mocap) | yes | Free, no login; no licence stated | no |
| AMASS directly | no | Login + non-commercial research licence | no |
| **CMU MoCap (ASF/AMC)** | short per-trial descriptions | Free, no login. FAQ: *"may be copied, modified, or redistributed without permission"*. Home page: *"you may not resell this data directly, even in converted form"* | **yes** |

KIT-ML and CMU both download without an account, but only CMU states a
licence, and it lets us redistribute (but not resell) derived data (such as the generated
and reference clips the viewer plays). The trade-off is that it has no
sentence-level text annotations, so this project uses **action conditioning**:
`data/cmu_index.csv` (the 2,435 trial descriptions the CMU search page lists, scraped by
`motiondiff/data/build_index.py`; the home page quotes 2,605 trials) is mapped to 7 actions with
keyword rules (`motiondiff/data/prepare.py`). A trial is kept only if exactly
one action matches, so mixed trials are dropped:

| action | trials available | used (cap 120) |
|---|---|---|
| walk | 417 | 120 |
| jump | 137 | 120 |
| run | 130 | 120 |
| dance | 79 | 79 |
| basketball | 34 | 34 |
| box | 18 | 18 |
| sit_stand | 12 | 12 |

Trials are picked round-robin across subjects, and the classes are imbalanced,
so training uses class-balanced sampling.

## Method

- **Parsing.** A small ASF/AMC parser and forward-kinematics module
  (`motiondiff/data/asfamc.py`, unit-tested) turns each trial into joint positions in metres,
  with Y up. Hands, fingers and thumbs are dropped, leaving **25 joints**.
- **Clips.** Motions are resampled to 20 fps and cut into **3 s windows**
  (60 frames, 0.5 s stride). Each window is canonicalised: the floor sits at
  y=0, the root starts at x=z=0, and the body faces +Z at frame 0.
- **Representation.** Each frame stores the absolute root position plus every
  other joint relative to the root (75 dims), z-normalised. Training adds
  left/right mirroring.
- **Model.** A 4-layer pre-norm transformer encoder (d=256, 4 heads). A
  single conditioning token (timestep embedding + action embedding) is
  prepended to the frame tokens. As in MDM, the model **predicts x₀** rather
  than ε.
- **Diffusion.** 1000-step cosine schedule. 10% label dropout during
  training enables **classifier-free guidance** (scale 2.5 by default). Sampling
  uses 50-step DDIM.
- **Losses.** MSE on x₀, plus MDM's geometric losses: a joint-velocity loss
  and a **foot-contact loss** that penalises foot velocity on frames where
  the ground-truth foot is planted.
- **Training.** AdamW, lr 2e-4, 1k-step warm-up (capped at 10% of `--steps` for short runs) then cosine decay, EMA weights
  (0.999), batch 64. Checkpoints are written atomically and the run resumes
  automatically.

### Evaluation (`python -m motiondiff.sample --eval`)

The split is by **subject**: about 15% of CMU subject
numbers are held out. CMU notes that one person can appear under more than
one number, and the held-out share varies a lot by class. Samples are
generated with the held-out label distribution and compared against held-out
real clips.

| metric | meaning |
|---|---|
| FID (hand-crafted) | Fréchet distance between z-scored motion descriptors (per-joint speed mean/std, joint heights relative to the root, joint spread, root height/speed). **Not comparable to published FIDs**, which use a learned motion encoder; use it to compare checkpoints and ablations. The train-vs-test real-data FID is reported as a reference, not a lower bound: it shifts with the label mix and the number of clips, and a 40-step dry run already scored below it (625 vs 903; measured before the warm-up and hip-facing fixes, so not reproducible on current code). |
| diversity | mean descriptor distance between random sample pairs (should match real) |
| foot skating | mean horizontal foot speed (m/s) while the foot is < 5 cm above the floor |
| jitter | mean joint acceleration (m/s²) |
| bone-length std | how much limbs stretch over time (m); real motion is about 0 |

## Results

Step 150k, 256 generated windows, DDIM 50 steps. Guidance 2.5 is the mean of seeds 0-2; guidance 1.0 is seed 0 only. Files: `runs/main/eval_step150000_g*_s*.json`. Success criteria were fixed in advance in [EVAL_PLAN.md](EVAL_PLAN.md). FID uses a hand-crafted descriptor and is **not comparable to published FIDs**.

| | FID ↓ | diversity → | foot skating (m/s) ↓ | jitter (m/s²) | bone-length std (m) ↓ |
|---|---|---|---|---|---|
| real held-out | 0 | 12.75 | 0.135 | 5.07 | ~0 |
| real train vs test | 36.68 | – | – | – | – |
| ours, guidance 2.5 | 30.05 | 12.09 | 0.242 | 4.01 | 0.004 |
| ours, no foot loss (ablation) | not run | | | | |
| ours, guidance 1.0 (ablation) | 32.30 | 10.92 | 0.221 | 2.94 | 0.003 |

Training time on an M4 (16 GB): 3.8 h for 150k steps.

Code version: this run was trained on the `MatiiiBL/motion-diffusion-mvp` branch before PR #1 was merged into it, so it predates the hip-based facing fix in canonicalisation, the 10% warm-up cap and the sampler input checks. A re-run on the merged code should confirm the numbers.

Caveats: generated FID is below the real train-vs-test floor, which this small descriptor allows but which should be checked for memorisation (nearest-neighbour search against training windows). Foot skating passes but sits near its 2x limit. The guidance gain (2.25 FID) rests on one guidance-1.0 seed.

Qualitative check (criterion 6, Dec 10 2026, Matías, blind mode in the viewer): **7/7 actions recognisable**. One generated jump clip was unclear; the other two jump clips read correctly, so jump passes. Basketball was judged against the real held-out basketball clip, since the judge did not know the gestures.

Viewer: _link once GitHub Pages is enabled_.

## Quick start

```bash
uv venv -p 3.12 && uv pip install -e '.[dev]'
pytest -q                                                  # 35 tests, offline, ~10 s on CPU

# tiny smoke run (2 trials per class, ~1 min download, ~1 min train)
python -m motiondiff.data.prepare --max-per-class 2 --out data/processed/smoke.npz
python -m motiondiff.train --data data/processed/smoke.npz --run runs/smoke --steps 100 --batch 32
python -m motiondiff.sample --ckpt runs/smoke/last.pt --eval --n-samples 64 --ddim-steps 10
python -m motiondiff.sample --ckpt runs/smoke/last.pt --export web/motions_smoke.json --export-per-class 1
```

### Full overnight run

**Scheduled for Wed 2026-12-09 22:00, stopping by Thu 2026-12-10 07:30.** A launchd
LaunchAgent (`scripts/launchd/com.matias.motion-diffusion-overnight.plist`,
installed in `~/Library/LaunchAgents/`) starts it. launchd keeps the job
across reboots once you log in. If the Mac is asleep at 22:00, the job
starts when it wakes.

```bash
scripts/overnight_train.sh status                                         # armed? running? last log lines
launchctl bootout gui/$(id -u)/com.matias.motion-diffusion-overnight      # disarm
STOP_BY="2026-12-11 07:30" scripts/overnight_train.sh                     # manual run / resume
```

The script runs under `caffeinate -i` and `nice -n 10`, and is safe to re-run.
Data prep skips files that are already downloaded, and training resumes from
`runs/main/last.pt`. Training gets a time budget of `STOP_BY` minus 25
minutes, then checkpoints and exits, leaving time for evaluation and export.
If another heavy ML job is running (for example a vla-atlas sweep), the
script waits in 10-minute steps. It gives up for the night if less than 2 h
would be left. The calendar entry repeats every year, but `ONLY_ON=2026-12-09`
turns any other date into a no-op. Everything is logged to
`runs/main/overnight.log`, and results go to `runs/main/eval_step*.json` and
`runs/main/motions.json`.

**Estimated time on an M4.** Two short batch-64 dry runs of the overnight
script trained at about 4–7 it/s while the Mac was in use. That puts the
default 150k steps at about **6–10.5 h**. The first run also downloads
roughly 500 trials from the CMU server (a dry run fetched about 460 in 10 min),
rate-limited because CMU asks not to crawl the database. Training gets the
9.5 h window minus the download, any wait for another ML job, and the 25
minutes kept for evaluation and export, so on a
slow night the time budget stops it before 150k steps, partway through the
cosine schedule.

### Viewer

```bash
cp runs/main/motions.json web/motions.json
python -m http.server -d web 8123               # open http://localhost:8123
```

Generated clips are drawn with blue bones and held-out real clips with green
bones; the root trajectory is shown in pink. To publish, first commit the
`web/motions.json` copied above (the repo has none yet), then enable GitHub Pages with
source "GitHub Actions" and run the **Deploy viewer to Pages** workflow
(manual trigger only). The viewer also lists `web/motions_smoke.json` if you
generate one locally (see Quick start). That file is git-ignored.

## Layout

```
motiondiff/data/asfamc.py    ASF/AMC parser + forward kinematics
motiondiff/data/prepare.py   download, label, window, canonicalise
motiondiff/representation.py positions <-> features
motiondiff/model.py          transformer denoiser
motiondiff/diffusion.py      schedule, DDIM, classifier-free guidance
motiondiff/train.py          resumable training loop
motiondiff/metrics.py        FID-like, diversity, foot skating, jitter, bone length
motiondiff/sample.py         sampling, evaluation, JSON export
web/index.html               three.js viewer
scripts/overnight_train.sh   resumable overnight pipeline
```

## Next steps (toward physics-based control / HSI)

- Text conditioning from the CMU descriptions using a frozen CLIP text encoder.
- Represent motion with rotations (6D), so outputs can drive a rig and IK isn't needed.
- Physics-based tracking: imitate the generated motions with a simulated humanoid (PHC-style), which would expose physically implausible frames.
- Scene constraints: condition on a target root path, or add contact guidance for chairs.

## Data credit

The data used in this project was obtained from mocap.cs.cmu.edu. The
database was created with funding from NSF EIA-0196217.
