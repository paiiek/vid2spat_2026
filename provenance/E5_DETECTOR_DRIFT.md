# E5-0 — the deployed candidate sets do not reproduce bit-exactly, and why that is fine

**Date** 2026-08-07 · **Status** diagnosed, with a protocol consequence.

## What happened

E5 needs pixel boxes to crop, and the deployed run never persisted any — only candidate azimuths.
So `e5_reproduce_candidates.py` re-runs the identical code path to obtain boxes, and checks itself
against `../E4_param_method/equirect_decomposition.json`.

The first check, written to demand exact equality, **failed: 27/27 frames differed** on the smoke
segment. Per the script's own instruction, work stopped there rather than building on it.

## Diagnosis

On `fold3_room12_mix003_574`, frame 0:

| | |
|---|---|
| reference | 11 detections |
| E5 (transformers 4.49.0) | 12 detections |

But the *shared* detections agree closely — pairs like −108.30/−108.33, −102.33/−102.35,
−22.25/−22.24, −21.36/−21.33, 30.71/30.74, 123.62/123.60. The disagreement is entirely in
**which borderline candidates survive the threshold**, not in where objects are.

Three measurements localise the cause:

1. **Not run-to-run noise.** Running `DET.detect` twice in one environment on one frame returns
   *bit-identical* boxes and scores. The detector is deterministic here.
2. **A cluster of scores sits right at the cut.** With `thr=0.20`, this frame has detections at
   0.2080, 0.2096, 0.2197, 0.2252, 0.2290. Any numeric difference of a few thousandths flips
   membership.
3. **It is a transformers-build difference.** The E5 venv (4.49.0) and the pre-existing
   `Sonic4D_baseline/.venv_s4d` (4.49.0) produce **identical** output, so the environment is
   reproducible. The `V1c_omniaudio` venv (4.46.2) **cannot** run this code at all —
   `post_process_grounded_object_detection()` there takes no `threshold` argument — which also
   proves the deployed run was not made on 4.46.2. The exact build that produced the stored file is
   not recorded anywhere, and no requirements file pins it.

Macro statistics, meanwhile, land on top of each other: **n = 27 vs 27** frames, and
**n_cand_mean = 10.56 vs 10.56**. The reproduction is faithful in aggregate and drifts only at the
threshold boundary.

## Consequence for E5 — the protocol, restated

Bit-exactness was never the bar, and chasing it would mean bisecting transformers builds against an
unrecorded original. What matters is that **the comparison is internally valid**, which is exactly
the design E4-R already used:

> *"The comparison is rule-vs-rule on identical candidate sets."*

So E5:

1. **Compares its re-ranker against a top-1 baseline computed from its own forward pass.** Both
   rules see the same candidates, so the drift cancels inside the comparison and cannot manufacture
   or hide an effect.
2. **Does not quote the published absolutes as its baseline.** The paper's 10.0° / 8.3° top-1 and
   6.3° / 5.1° oracle belong to the original forward pass. E5 reports its own reproduced values
   alongside them, and the drift between the two is measured and recorded in `e5_candidates.json`.
3. **Still reports the frame-median statistic**, per the pre-registration and the separate
   reconciliation note — that constraint is unaffected by any of this.

## Lesson worth keeping

Two things the deployed run should have persisted and did not: the **pixel boxes**, and the
**environment that produced them**. Neither is recoverable after the fact, and their absence cost a
re-run plus this investigation. Any E5 output persists boxes, scores, the top-1 index, and a
`pip freeze`.
