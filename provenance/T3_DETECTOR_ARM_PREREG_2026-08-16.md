# T3 — pre-registering the speaker-detector arm: a true pre-registration is NOT possible on the
# corpus already used, so this registers a replication on a specific untouched slice instead

**Written 2026-08-16, before any run of the frozen pipeline defined below.** Template and rigour
copied verbatim from `spike_week12/E5_av_rerank/E5K_PREREGISTRATION_2026-08-15.md` and
`E5_PREREGISTRATION.md` (2026-08-07), which is the project's standing pre-registration protocol.

## 0. What the Limitations sentence concedes, and what would fix it

`main.tex` Limitations says the speaker-detector arm (ASD / identity propagation) is **post-hoc
throughout**. That is accurate: every number the arm has produced (E5-B through E5-K) was measured
on data that had already informed at least one earlier decision about the pipeline. A pre-registered
result would need (a) a **frozen** pipeline, defined before looking at outcomes, and (b) a
**held-out** set the frozen pipeline has never touched, on which a numeric decision rule is stated
**before** the run. §1–2 show why (b) fails for the corpus as previously used, and §3 registers the
one slice that still satisfies it.

## 1. What is frozen: the pipeline under test

The arm is **E5-I identity propagation**, strict face linker, scored in the deployed person-candidate
space — the configuration `E5I_VERDICT_2026-08-14.md` calls "the strongest deployable speech number
the project has" and the one the paper's Limitations sentence refers to. Concretely:

| element | value | source |
|---|---|---|
| face detection + candidate boxes | `e5_candidates.json` cached forward pass, same as scores the paper's own top-1 | `e5i_identity_propagation.py:face_stage` |
| ASD model | TalkNet (`talkNet.py`), block scores at 1/2/3 s context, **mean** over blocks (not E5-K's max — that registered prediction failed) | `e5b_asd_rerank.py:talknet_score` |
| face linker | **strict** (`e5b_asd_rerank.py`'s linker), not gap-tolerant — E5-I's own robustness table shows gap-tolerant *loses* on this arm | `e5b_asd_rerank.py` |
| `MIN_TRACK` | 0.05 (fixed since E5-E; 0.30 demonstrably discarded correct faces — a bug fix, not a sweep) | `e5i_identity_propagation.py:44` |
| `AZ_GATE` | 30° — not new, the paper's own correctness radius | `e5i_identity_propagation.py:40` |
| `PATIENCE5` | 2 frames @ 5 fps (0.4 s), a priori | `e5i_identity_propagation.py:41` |
| identity propagation rule | ASD identifies *who* on frames with a trackable face; that identity is propagated to the person-candidate track across frames without a face, via `AZ_GATE`-gated linking | `e5i_identity_propagation.py:best_face_track` + person-track carry |
| candidate audio | W (omni) channel only, no mocap in the selection path | inherited from `E5_PREREGISTRATION.md` non-circularity conditions 1–3 |

**No parameter in this table may be changed after this document is committed.** If the frozen
pipeline needs a code fix to run at all (e.g. a path error), that is permitted; any change to a
number above is not, and would restart the registration.

## 2. Why a true pre-registration is not possible on data already used

STARSS23's dev set, as this project has downloaded it, contains only folds 3 and 4
(`dev-{train,test}-{tau,sony}`, confirmed by directory listing — no fold1/2/5/6 present). Two
independent enumerations of "qualifying speech movers" already exist in this corpus:

- **The strict set (n=8):** single-source, **segment** `az_span ≥ 30°`, ≥5 s, video present
  (`V1b_phase2/pick_windows.py`). This is the set E4-SPEECH, E5-B through E5-K, and the paper's
  42.4° speech number are all built on.
- **The loose set (n=9):** the C4-consistent **window** `az_span ≥ 20°` filter used by
  `equirect_param_all.json` ("the entire qualifying mover population", 43 windows total, 9 of them
  speech). 5 of its 9 speech windows are the same 5 non-catastrophic tags from the strict set
  (`SPEECH_POPULATION_DIVERGENCE_2026-08-09.md`).

Both sets have been **exhausted** by the detector arm's own development history:

1. The strict 8 were used to build and score every version of the arm (E5-B → E5-K). E5-I reports
   its own headline number on all 8.
2. The 13 non-speech movers were nominally "held out from Arm B" during E5-E..H's *development*
   (`e5h_gap_tracking.py:165`), but that only ever meant held out from **tuning**, not from
   **testing**: E5-I already scored on all 13 non-speech movers (`E5I_VERDICT_2026-08-14.md` bullet
   2: 10.0 → 12.9° median), and E5-K then used the same 13 again as its own held-out primary
   endpoint (P1, **FAILED**). Re-using them a third time to "pre-register" the arm would not be a
   held-out test; it would be the same 13 clips being asked a third question after two failed and
   passed unevenly.
3. The strict-set/loose-set overlap (5 tags) is inside the strict 8 and therefore already used.

**Conclusion: there is no speech data left in this corpus that the detector arm — in any of its
configurations — has not already touched, either for tuning or for a prior registered test.** A
pre-registration that reused any of the 21 movers (8 speech + 13 non-speech) already in play would
be a re-analysis of looked-at data wearing pre-registration's clothes, exactly the failure mode
`E5K_PREREGISTRATION_2026-08-15.md` was written to avoid. Per the task brief's own instruction, this
is the case where the honest move is a **replication on a specific untouched fold**, not a
pre-registration claiming novelty it does not have.

## 3. What is genuinely untouched: 4 speech windows, never scored by the detector arm

`equirect_param_all.json`'s loose (`az_span ≥ 20°`) speech population has **4 windows the strict-8
selection excluded and no E5 script has ever loaded, scored, or used to make a decision**:

| tag | clip | class | video file (confirmed present) | top-1 baseline AzMAE (mocap-free equirect, `equirect_param_all.json`) |
|---|---|---|---|--:|
| `fold3_room4_mix007_1034` | fold3_room4_mix007 | Mspeech | `video_dev/dev-train-tau/fold3_room4_mix007.mp4` | 5.1° |
| `fold3_room9_mix002_1540` | fold3_room9_mix002 | Fspeech | `video_dev/dev-train-tau/fold3_room9_mix002.mp4` | 2.9° |
| `fold3_room9_mix005_535` | fold3_room9_mix005 | Fspeech | `video_dev/dev-train-tau/fold3_room9_mix005.mp4` | 4.5° |
| `fold4_room10_mix005_843` | fold4_room10_mix005 | Mspeech | `video_dev/dev-test-tau/fold4_room10_mix005.mp4` | 8.0° |

These 4 windows have been used exactly once before, by the mocap-free equirect **parameter** readout
(`equirect_param_doa_all.py`, a different, simpler pipeline — no face detection, no ASD, no
tracking). They have never been seen by any TalkNet/face-linking/identity-propagation code, never
informed `MIN_TRACK`, `AZ_GATE`, `PATIENCE5`, or the choice of strict-vs-gap linker, and never
appeared in any E5 verdict. That makes them a legitimate held-out set **for this arm**, even though
they are not held out for the project's mocap-free-readout claim.

**Honest limitation of this held-out set, stated before running anything so it cannot be explained
away afterward:** all 4 already score well (2.9°–8.0°) under the plain top-1 baseline — none is a
near-antipodal catastrophe like the 3 that motivate the arm in the strict-8 set. This replication can
therefore show whether the frozen pipeline **holds without regressing** on ordinary speech windows,
and it can catch a **new** catastrophic misattribution if one occurs, but it cannot re-demonstrate
the arm's headline mechanism (fixing an existing near-180° failure), because this held-out set does
not contain one. That is a fact about which windows are available, not a property chosen after
seeing scores — the baseline column above is the same one already published in
`equirect_param_all.json` before this document was written.

## 4. Registered predictions and decision rule (numeric, stated before the run)

**Primary endpoint — median AzMAE over the 4 held-out speech windows, strict linker, E5-I
identity-propagation pipeline exactly as frozen in §1.**

- **Success:** median ≤ 8.0° (i.e., no worse than the worst of the 4 top-1 baselines) **and** no
  individual window regresses past 30° (the paper's own correctness radius — a window crossing it
  would mean the arm manufactured a new failure on a case the baseline did not have).
- **Failure:** median > 8.0°, or any window's error exceeds 30° while its top-1 baseline was under
  30° (i.e., the arm breaks a window that was previously fine).

This mirrors E5-K's P1 form (a numeric bar fixed from the comparator's own worst case, stated before
the run) and is deliberately conservative: because none of the 4 windows is a known hard case, a
"beats top-1" bar would reward noise near an already-low floor, whereas a "does not break what
already worked" bar is the correct test of whether the frozen mechanism is safe to call
pre-registered on new data.

**Secondary endpoint (not primary, reported regardless of P1).** Per-window win/loss count against
top-1, and the propagation coverage fraction (fraction of frames whose azimuth came from a
propagated identity rather than top-1 fallback) — reported for transparency about how much the arm
actually did on these 4 windows, exactly as E5-I reports coverage for its headline set.

**Non-speech companion (optional, not primary).** If time permits, the same frozen pipeline may
additionally be run on any non-speech STARSS23 movers outside the 13 already in play — but a search
for such a set was **not** performed for this document (the 13 non-speech movers already appear to
be STARSS23's exhaustive qualifying set for that class too, per `E4_DECOMPOSITION_VERDICT.md`'s
n=13/"entire" framing); if none exist, this companion is dropped, not substituted with data that has
been used before.

## 5. Stopping rule

**One run. No second configuration, no threshold adjustment, no linker swap after seeing the
result.** If the primary endpoint fails, this is reported as a failed replication and the paper's
Limitations sentence ("post-hoc throughout") stands unchanged and gains a footnote pointing at this
file and its verdict. If it passes, the paper may say the arm was tested once on 4 windows the
detector-arm pipeline had never seen, and state the result — but see §6 on what that would and would
not license claiming.

## 6. What this can and cannot buy, even in the best case

- This is a **replication under a frozen configuration**, not a discovery run. If it passes it
  upgrades the honesty of the post-hoc caveat (from "no held-out test exists" to "tested once,
  held-out, and held") — it does **not** promote the arm to a deployable method, and it does not
  license removing the "post-hoc" language for the strict-8/non-speech-13 numbers, which remain
  exactly what they were.
- n = 4 is small and, per §3, cannot exercise the arm's core claim (fixing antipodal
  misattribution) because none of the 4 windows has that failure mode. A pass here is evidence of
  "does not break," not evidence of "reproduces the headline fix."
- If the corpus is later extended (more STARSS23 folds, or a second corpus), *that* would be the
  right venue for a pre-registration that can actually test the mechanism the arm exists for. This
  file's kill criterion in §4 is the honest ceiling reachable **before the ICASSP deadline** on data
  this project already has.

## Kill criterion, stated plainly

**If the median on the 4 held-out windows exceeds 8.0°, or if the arm pushes any of the 4 windows
past the paper's own 30° correctness radius when top-1 did not, the detector arm does not survive
this replication test**, and the paper's text should say so alongside the existing post-hoc caveat —
not omit the attempt. Whatever happens, the outcome is written into a companion
`T3_DETECTOR_ARM_VERDICT_*.md` file before `main.tex` is touched, following the same rule
`E5K_VERDICT_2026-08-15.md` followed when its own primary endpoint failed.
