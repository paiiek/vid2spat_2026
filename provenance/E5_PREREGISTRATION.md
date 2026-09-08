# E5 — learned audio-visual re-ranking of the attribution gap: PRE-REGISTRATION

**Written 2026-08-07, before any E5 result exists.** Nothing in this file may be edited after the
first run; corrections go in a dated appendix. This follows the protocol E4-AV used, which is what
made its negative result credible.

## Why this experiment

E4-R and E4-AV closed the training-free half of the attribution question:

| rule | pooled median | source |
|---|--:|---|
| **top-1 (deployed detector ranking)** | **10.0\deg** | E4-R, n=21 |
| per-frame circular median | 68.3 | E4-R |
| densest azimuth cluster | 91.2 | E4-R |
| smoothest-track dynamic program | 95.7 | E4-R |
| training-free AV synchrony | worse than top-1 in every group, 30/43 segments | E4-AV |
| **oracle over the detector's own candidates** | **6.3** | E4-R |

The correct object is already among the candidates in 96% of frames, and no geometric prior and no
hand-built synchrony cue recovers any of the gap. Both verdicts name the same remaining lever: a
**learned** audio-visual correspondence that knows which object is *sounding*.

## The statistic — non-negotiable

Report the **per-segment frame MEDIAN**, then median/mean over segments, exactly as
`oracle_attrib_decomp.py:79` does. A frame *mean* silently inflates every number on this
right-skewed distribution and would make a working method look broken. See
`../E4_param_method/E4_STATISTIC_RECONCILIATION_2026-08-07.md`.

Comparators, in that statistic: **top-1 10.0\deg (n=21) / 8.3\deg (n=43)**; **oracle 6.3\deg (n=21)
/ 5.1\deg (n=43)**.

## Non-circularity — the conditions this experiment must not violate

1. **Audio input is the W (omni) channel only.** W carries no direction, so the azimuth being
   predicted cannot leak into the score. (Same guarantee E4-AV relied on.)
2. **The re-ranker sees crop pixels and audio, never a box coordinate.** Position must not be an
   input, or the model can learn "centre = correct".
3. **No mocap anywhere in the selection path.** Mocap appears only in scoring and in the oracle.
4. **No per-scene fitting.** One set of hyperparameters fixed before the run, applied to every class.
5. **Same candidate sets, same detector, prompts, threshold and longitude map as the deployed run.**
   Only the selection rule changes — the E4-R design, so results are directly comparable.

## Arms

**Arm A — ImageBind.** Embed the segment's W audio and each candidate crop into ImageBind's joint
space; rank candidates by cosine similarity. This is the lever E4-R and E4-AV both name.

**Arm B — active speaker detection**, run only where it is defined (the speech movers). Motivated
by where the error actually is: the paper's worst failures are 3 speech segments at 154--164\deg,
near-antipodal, "the detector having confidently grounded the wrong person among several equally
person-shaped candidates". ASD is a mature, targeted solution to exactly that. **Note a known
obstacle: the deployed pipeline runs at 5 fps, and lip-motion coupling lives at tens of
milliseconds** — E4-AV already flagged 5 fps as a weakness of its own synchrony cue. Arm B therefore
requires re-extracting frames at ~25 fps for the 8 speech movers before it means anything, and if
that is not done, Arm B is not evidence.

## Pre-registered expectations

Written now, so they cannot be fitted afterwards.

1. **Arm A will help on the object/domestic failures and not on the speech failures.** Reasoning:
   ImageBind is trained on audio-image pairs and so captures *category-level* correspondence, and the
   domestic blow-ups (two windows >120\deg) look category-level. The speech blow-ups are
   *instance-level* — choosing among several people who are all correctly "person" — and category
   semantics cannot separate them.
2. **Pooled improvement over top-1 will therefore be small, and could be zero.** I do not expect Arm
   A alone to approach the 6.3\deg ceiling. A pooled median anywhere below 10.0\deg is a positive
   result; matching the ceiling would surprise me.
3. **A specific way to be wrong:** the detector's top-1 already uses the *ground-truth class* as its
   prompt, so it has better category information than ImageBind can infer from audio. If category is
   all ImageBind contributes, it should **not** beat top-1 anywhere, and Arm A returns a third
   negative.
4. **Arm B, if run at adequate frame rate, is the higher-probability arm** on the segments that
   dominate the error, even though it applies to a narrower slice.

## Required controls (run these before believing any positive)

- **Position-bias control.** Score candidates with the audio replaced by audio from a *different*
  segment. If the ranking barely changes, the score is reading box size/centrality, not
  correspondence.
- **Permutation null**, as in E4-R: keep each frame's candidate set, shuffle the target azimuth.
- **Per-segment win/loss count**, not just aggregates — E4-AV was better on 13/43 and worse on
  30/43, which aggregates alone would have hidden.
- **Score-vs-error correlation.** E4-AV's cue was *anti*-predictive (+0.288); a real signal must at
  least be negatively correlated with error.

## Gate

**GO** if Arm A or Arm B beats top-1 on the pooled frame-median statistic, survives the
position-bias control, and wins on more segments than it loses. **NO-GO** otherwise — in which case
E5 becomes the third measured negative, and the paper's claim strengthens from "no geometric prior
and no training-free cue" to "and no off-the-shelf learned correspondence either", which is a
publishable tightening of the diagnosis even though it is not a method.

Either outcome is written up. That is the point of registering the gate now.

## Environment note (2026-08-07)

The machine has 2x RTX 2080 Ti (11 GB) and an **NVIDIA driver at 12.2**, so CUDA builds must be
**cu121**; the `multiFAD/.venv_fad` torch is cu130 and silently runs CPU-only. Working reference:
`V1c_omniaudio/.venv_omniaudio` (torch 2.4.1+cu121). E5 uses its own `.venv_avrank` on
torch 2.5.1+cu121. An ImageBind checkout exists under another user's home
(`/home/esshin/...`) — **do not use it**; install our own copy.
