# Evaluation plan: overnight run 2026-12-09 → 12-10

Written **before** the run, so success criteria cannot drift to fit the results.

## What is run

| item | setting |
|---|---|
| data | CMU MoCap, 7 actions, ≤120 trials/class (~503 trials), 3 s windows @ 20 fps |
| split | by subject, 15 % held out (`subject_split`, seed 0); fixed for all evals |
| model | `runs/main/last.pt`, EMA weights, training seed 0 |
| sampler | 50-step DDIM, classifier-free guidance 2.5 |
| eval set | 256 labels drawn (seed 0) from the held-out label distribution; generated motions compared with *all* held-out windows |

`scripts/overnight_train.sh` writes one file per (guidance, sampling seed):
`runs/main/eval_step{N}_g{G}_s{S}.json`.

## Metrics (see `motiondiff/metrics.py`)

FID (hand-crafted descriptor, z-scored by real test stats; **not comparable to
published FIDs**), diversity, foot skating (m/s), jitter (m/s²), bone-length std (m).

## Baselines and references

| reference | how it's obtained | role |
|---|---|---|
| **real train vs test (floor)** | real train windows sampled with the *same label mix and count (256)* as the generated set | best achievable FID: the unseen-subject gap only |
| real held-out | metrics of the test windows themselves | targets for diversity, foot skating, jitter, bone std |
| **guidance 1.0** (ablation) | same checkpoint, no CFG, sampling seed 0 | does CFG help? |
| step-40 smoke checkpoint | `runs/dryrun*/eval_*` | sanity: the trained model should beat an untrained one by a wide margin |
| no-foot-loss model (ablation) | **not run tonight**, needs a second training run (`--w-foot 0`) | listed in README; schedule separately |

## Seeds

- Sampling seeds **0, 1, 2** at guidance 2.5. Report mean ± std over the 3 seeds.
- Label draw and split are fixed (seed 0), so seed-to-seed spread reflects sampling noise only.
- One training seed (0) only. Training-seed variance is **not** measured, so differences
  smaller than ~2× the sampling std should not be claimed as real.

## What counts as success

Decided now, judged on the mean over the 3 seeds at guidance 2.5:

1. **Run health (must pass).** Training reaches ≥100k steps or the time budget, with no NaN loss
   in `log.jsonl`. The final `rec` loss is below its value at step 1k. All 4 eval files plus
   `motions.json` exist.
2. **Fidelity.** FID ≤ **2 ×** the real-train-vs-test floor, and ≥ 5× better than the step-40 smoke checkpoint.
3. **Physical plausibility.** Foot skating ≤ **2 ×** real held-out. Bone-length std ≤ **0.02 m**.
   Jitter within **±50 %** of real held-out.
4. **Diversity.** Within **±20 %** of real held-out (no mode collapse, no noise).
5. **CFG is worth it.** Guidance 2.5 has a lower FID than guidance 1.0 (beyond the seed std).
6. **Qualitative.** In the viewer, ≥ 5 of 7 actions are recognisable from the 3 generated
   clips each (judged blind against the action name, before reading the metrics).

Criterion 1 failing = the run failed (debug, re-run). 1 passing but 2–4 failing = the run
works but the model underfits or is broken (inspect the loss curve and the viewer before tuning).
All passing = fill in the README results table.

## Known limits

- Classes with no held-out subject are absent from the eval (`test_label_counts` in each eval file shows which).
  Small classes (box 18, sit_stand 12 trials) may be missing or have only a few windows.
- With ~100-dim descriptors, FID at n=256 is biased upward. Compare only against the floor at the same n,
  which is why the floor is now computed at the same n.
