# E5-E/F/G/H — the attribution gap IS closable by audio-visual correspondence; the barrier is visibility

**Date** 2026-08-07 · **Status** **CONDITIONAL POSITIVE.** This supersedes the reading of E5-B/C/D,
which reported ASD as a flat negative. The negative was real end-to-end but its cause was
misdiagnosed twice, and the audit that finally located it also overturns the conclusion.

> **Post-hoc.** Everything here follows the Arm B pre-registration's gate having already been
> evaluated and failed. These are diagnostic follow-ups, not registered predictions, and are
> labelled as such throughout. The one new hyperparameter (`PATIENCE`) was fixed a priori at 0.5 s
> and not swept, and the non-speech movers were held out from Arm B entirely.

## The headline

| | median |
|---|--:|
| top-1 (detector ranking), all frames | 41.9° |
| **ASD, on the frames its chosen track actually covers** | **4.5°** |
| ASD, on the remaining frames (top-1 fallback) | 42.0° |
| oracle (closest candidate to mocap) | 3.8° |

> **SUPERSEDED for the paper (2026-08-14).** The paper no longer quotes the 4.5° figure. It
> was replaced by the aggregate identity-propagation result (speech 42.4 → 12.4°) in
> `E5I_VERDICT_2026-08-14.md`, and this file's linker dependence is analysed in
> `E5GH_RECONCILIATION_2026-08-14.md`. Everything below stands as measured.

**Where audio-visual correspondence has an opinion, it is within 0.7° of the oracle.** It fixes the
paper's worst failures outright:

| segment | top-1 | ASD on covered frames | oracle |
|---|--:|--:|--:|
| fold3_room4_mix001_645 | 163.4 | **3.0** | 2.7 |
| fold3_room4_mix001_540 | 166.7 | **2.4** | 3.8 |
| fold3_room6_mix004_995 | 161.5 | **7.9** | 12.0 |
| fold3_room21_mix017_147 | 75.8 | **9.7** | 10.2 |

Those 163° and 167° errors are the near-antipodal speech failures the paper leads with. They are not
irreducible. They are solved by a signal that knows which face is speaking.

**The catch:** the chosen track covers only **15%** of frames (24% after the tracking fix), so ~85%
of the end-to-end number is top-1 fallback and the aggregate gain disappears.

## How this was found — three wrong diagnoses, then the audit

E5-B reported ASD at 63.0° vs top-1 41.8° and blamed, in order:

1. **Equirect distortion.** Measured and refuted: these faces sit at median |elevation| 8.2°, so the
   stretch is 1.01×, and an equirect crop correlates 0.964 with its rectilinear render.
2. **Crop framing.** Implemented TalkNet's 0.4·bs downward offset in angle. Changed nothing (93.3
   either way).
3. **Face resolution.** Refuted by E5-E: TalkNet ranks the correct track first at **32 px** and at
   **255 px** alike. Size predicts nothing.

The audit (`e5e_track_audit.py`) asked the question that mattered — *was the correct face ever
scored?* — and found the actual defect:

| | |
|---|--:|
| segments where no correct track exists (detector/tracker failure) | **0 / 8** |
| segments where the correct track was **discarded by our own `MIN_TRACK=0.30` filter** | **4 / 8** |
| segments where the correct track was scored | 4 / 8 |
| **TalkNet's rank of the correct track, among all scored** | **#1 in 8 / 8** |
| chance of rank #1 under random ordering | 0.11 |

TalkNet was ranking the right face first **every time** — *in that candidate pool*.

> **CORRECTION 2026-08-14 (E5-J).** That pool was small because `MIN_TRACK=0.30` had already removed
> most competitors. Re-measured with the pool actually used from E5-F onward (`MIN_TRACK=0.05`,
> 5–15 scored tracks per segment), the correct track ranks **#1 in only 3/8 segments** (strict) and
> **2/8** (gap), and is ranked *last* in one. The "8/8" is real but is not the general statement it
> reads as; do not quote it as "TalkNet always ranks the right face first".
> See `e5j_length_vs_score.json` and `E5GH_RECONCILIATION_2026-08-14.md`.

A filter we introduced was throwing that face away before the model saw it in half the segments, and
where it survived, the winning track was too short to carry the answer.

## What each fix was worth

| run | change | speech median | win/loss | coverage |
|---|---|--:|--:|--:|
| E5-B | as registered (`MIN_TRACK=0.30`) | 63.0 | 2/5 | — |
| E5-F | filter dropped to 0.05 | **41.7** | **6/0** | 0.15 |
| E5-H | + gap-tolerant tracking (0.5 s patience, interpolated) | 41.9 | 3/3 | 0.24 |

Dropping the filter removed the *damage* — ASD stops losing to top-1 anywhere — but adds only 0.1°,
because the fallback dominates. Gap-tolerant linking raised coverage from 0.15 to 0.24 and still did
not move the aggregate.

**Held-out check** (non-speech movers, never used by Arm B), same configuration: top-1 56.8, ASD
56.8, oracle 8.9, coverage 0.34, win/loss 6/4. Same shape: no aggregate gain, no aggregate harm.

## What is actually blocking it

Not the model, not resolution, not distortion, not the filter any more. **Coverage.** The correct
face is detectable and trackable in only about a quarter to a third of frames. People turn away, are
occluded, or fall below the detector's threshold, and no amount of linking recovers a face that was
never detected.

That is a property of 360 room recordings, not a bug we can patch, and it is the honest boundary of
this result.

## What this means for the paper

The current text says no rule we test recovers any of the gap. **That is now too strong and must be
narrowed**, because it is false in the conditional form that matters:

- *End-to-end*, still true: no arm beats the deployed top-1 on the pooled statistic.
- *Conditionally*, false and much more interesting: given a trackable face, audio-visual
  correspondence closes the attribution gap almost entirely (4.5° against a 3.8° oracle and a 41.9°
  baseline).

The paper's forward-looking claim should become the sharper one this actually supports: attribution
is not an open modelling problem — an off-the-shelf active speaker detector already solves it where
the sounding object is visible — and the deployment barrier is **sounding-object visibility and
persistence**, not correspondence.

## Threats to this result, stated plainly

- **Post-hoc.** The gate was pre-registered and failed; everything above came after. The conditional
  number is not a registered result and should be presented as a diagnosis, not a benchmark.
- **`MIN_TRACK` 0.30 → 0.05 was chosen after seeing that 0.30 discarded correct faces.** It is a bug
  fix, not a sweep, but it was still selected with knowledge of the test data.
- **"Covered frames" is selected by the model's own track.** It is not a random subsample, so 4.5°
  is a conditional accuracy, not an achievable operating point.
- n = 8 speech movers, 15 non-speech. Small.
