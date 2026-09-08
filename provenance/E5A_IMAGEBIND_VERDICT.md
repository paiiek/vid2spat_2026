# E5-A — an off-the-shelf learned audio-visual embedding does not recover the attribution gap

**Date** 2026-08-07 · **Status** **NEGATIVE, pre-registered, and failed on all three gate criteria.**
With E4-R (geometric rules) and E4-AV (training-free synchrony) this is the **third** measured
negative on the attribution gap.

Gate and expectations were fixed in `E5_PREREGISTRATION.md` before any number existed.

## Result — n=23 movers, AzMAE (per-segment frame median, then median/mean over segments)

| group | n | top-1 (own run) | **ImageBind** | mismatch control | oracle |
|---|--:|--:|--:|--:|--:|
| pooled | 23 | **9.9 / 47.3** | **73.0 / 75.7** | 81.1 | 7.1 / 11.2 |
| non-speech | 15 | 9.9 / 33.6 | 73.0 / 73.9 | 81.1 | 6.2 / 6.0 |
| speech | 8 | 42.2 / 73.0 | 52.5 / 79.0 | 112.8 | 10.4 / 21.0 |

- **Worse than top-1 pooled and in both groups.**
- **Win/loss: 5 better, 16 worse, 2 tied** — worse than a coin flip, so no win is hiding inside
  the aggregate.
- **corr(chosen score, error) = −0.153.** Nominally the right sign, unlike E4-AV's +0.288, but far
  too weak to threshold on.

## The mismatch control is what kills it

Re-scoring every candidate with audio taken from a **different segment** gives 81.1° against the
real audio's 73.0° — nearly the same answer. And the two rankings **agree on 50% of frames on
average** (median 0.48). Half the time, which candidate ImageBind picks does not depend on what the
audio is at all.

That is the pre-registered position-bias control doing its job: the score is dominated by crop
appearance, not by audio-visual correspondence. Whatever this arm ranks by, it is mostly not the
audio.

## Post-hoc, and labelled as such

*Not pre-registered; recorded because it shapes the next step, not because it rescues this one.*

Where the audio **did** move the pick, the damage is smaller: corr(mismatch-agreement,
improvement) = **−0.393**, and splitting on it,

| subgroup | n | median improvement vs top-1 | wins |
|---|--:|--:|--:|
| audio changed the pick (agreement < 0.2) | 7 | **−1.4°** | 3/7 |
| audio barely mattered (agreement ≥ 0.5) | 11 | **−37.9°** | 1/11 |

The three largest single wins are all in the first group (154.3→15.8, 102.0→19.4, 135.4→107.0).
**But that subgroup is still a wash — 3 wins in 7, median improvement negative.** So this does not
support a "it works when the audio matters" claim, and must not be reported as one. What it
supports is narrower: the failure is not that audio-visual correspondence is useless in principle,
it is that this instantiation's score is swamped by appearance.

## Honest scope — what is NOT shown

This falsifies **one instantiation**, as E4-AV did for synchrony. Specific weaknesses, stated so
nobody over-reads the negative:

- Crops are resized to 224×224 **ignoring aspect ratio**, so tall thin person-boxes are distorted.
- The audio embedding is **segment-level (5 s)** and compared against **per-frame** crops, so there
  is no temporal alignment; a re-ranker that scores short audio windows against their own frames is
  untested.
- ImageBind was trained on **whole images and video**, not tight object crops; cropping removes the
  scene context its vision tower expects.
- Distant sources yield small crops that may carry little signal at all.
- Only ImageBind was tried. AudioCLIP, CAV-MAE and LanguageBind are untested.

## Gate outcome

Pre-registered gate: *GO if it beats top-1 on the pooled frame median, survives the position-bias
control, and wins on more segments than it loses.*

| criterion | result |
|---|---|
| beats top-1 pooled | **NO** (73.0 vs 9.9) |
| survives position-bias control | **NO** (mismatch 81.1 ≈ real 73.0) |
| wins more than loses | **NO** (5 vs 16) |

**NO-GO on all three.**

## What this does for the paper

Exactly what the pre-registration said a negative would do. The claim tightens from *"no geometric
prior and no training-free cue recovers the gap"* to **"and no off-the-shelf learned audio-visual
embedding does either"** — three independent families measured, not asserted. That converts the
future-work gesture into a bounded, evidenced statement about what the residual actually requires.

It also sharpens what is left: the remaining candidates are **temporally aligned** and
**task-specific** rather than generic — Arm B, active speaker detection, is the concrete one, and
it targets precisely the segments that dominate the error (speech, 42.2° median here, with the
near-antipodal failures). Arm B is untested and still requires re-extracting frames above 5 fps
before it means anything.

**Comparability note.** The top-1 baseline above is this run's own (9.9° pooled median), not the
published 10.0°/8.3°, because the detector build has drifted — see `E5_DETECTOR_DRIFT.md`. All
three rules here come from one forward pass, so the comparison is internally valid; the absolute
numbers are not interchangeable with the paper's.
