# T3 verdict — the registered replication FAILED. The detector arm stays post-hoc.

**Run 2026-08-20, once**, per the stopping rule in `T3_DETECTOR_ARM_PREREG_2026-08-16.md` §5.
Runner `spike_week12/E5_av_rerank/t3_heldout_replication.py`, log `t3.log`, numbers
`t3_heldout_replication.json`. Frozen configuration exactly as registered (§1): strict linker,
`MIN_TRACK=0.05`, `AZ_GATE=30`, `PATIENCE5=2`, TalkNet mean over 1/2/3 s blocks, W-channel audio,
scored in the deployed person-candidate space. The gap-tolerant linker is not the registered arm and
was not run. Nothing was changed after seeing a number.

## Result

| held-out window | published top-1 | this run's top-1 | **E5-I** | oracle | face cov | ident cov |
|---|--:|--:|--:|--:|--:|--:|
| `fold3_room4_mix007_1034` | 5.1 | 5.2 | 6.2 | 5.2 | 0.13 | 0.96 |
| `fold3_room9_mix002_1540` | 2.9 | 3.1 | 3.2 | 2.0 | 0.11 | 1.00 |
| `fold4_room10_mix005_843` | 8.0 | 8.0 | **6.1** | 6.1 | 0.19 | 0.96 |
| `fold3_room9_mix005_535` | 4.5 | 4.6 | **59.3** | 3.6 | 1.00 | 0.93 |

Forward-pass drift is ≤0.2° on every window (published vs this run's top-1), so the arm's numbers
are being compared against the same baseline the pre-registration quoted, not a re-measured one.

**Primary endpoint (§4): FAIL.** The median, 6.2°, clears the ≤8.0° half of the bar — but
`fold3_room9_mix005_535` goes from 4.6° under plain top-1 to **59.3°**, crossing the paper's own 30°
correctness radius on a window the baseline had comfortably right. That is the registered failure
clause verbatim: *"any window's error exceeds 30° while its top-1 baseline was under 30° — i.e. the
arm breaks a window that was previously fine."*

**Secondary (reported regardless):** win/loss vs this run's own top-1 = **1/3**; mean identity
coverage 0.96. The arm was not idle — it wrote 96% of the frames — so this is a result about the
mechanism, not about coverage.

## What the failure says, and what it does not

The broken window is the one where the **face evidence was strongest**: `cover_face = 1.00` and 26
anchor frames, against 0.11–0.19 and 3–5 anchors on the three windows that held. The arm did not
fail for lack of a face to identify; it identified confidently and identified the **wrong person**,
then propagated that identity across 93% of frames — which is precisely the failure mode
identity-propagation exists to prevent, appearing here in the opposite direction. On the three
windows with sparse face evidence the arm was near-inert and tracked top-1 to within ~1°.

This is a **failed replication**, and it is worth more than the arm's headline: the strict-8 set that
produced 42.4 → 12.4° contains three near-antipodal top-1 catastrophes for the arm to repair, so on
that set a confident mis-identification can only help or wash out. The held-out four contain none —
and there the same confident mechanism is a **liability**, not a fix. n=4 remains small and one
window drives the verdict; that is a limit on how strongly this generalises, not a reason to rerun.

## Consequences (already the pre-registered plan, §5–§6)

1. `main.tex`'s Limitations sentence — the speaker-detector arm is **post-hoc throughout** — stands
   unchanged. Track 3 does not lift it.
2. It gains a footnote pointing here: the arm was tested once, held-out, and **did not hold**.
3. **Do not** re-run with the gap-tolerant linker, a wider `AZ_GATE`, or a confidence floor on the
   anchor vote. Every one of those is threshold adjustment after seeing the result, forbidden by §5,
   and the 4 windows are now spent.
4. The failure mode is the honest next question for a future cycle with new data: *when is a
   high-coverage ASD identity wrong, and can that be detected without mocap?* It cannot be asked on
   this corpus any more.

**Track status after this run:** T1 (listening test) is the only open track — materials, stimuli and
practice set are rendered and PDF'd; it is blocked on listener recruitment alone. T2 is a wall
(`LIMITATIONS_OVERCOME_ANALYSIS_2026-08-16.md` §B2), and T3 is now closed negative.
