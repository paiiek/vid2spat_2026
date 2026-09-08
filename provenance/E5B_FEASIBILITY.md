# E5-B — feasibility gate for active speaker detection, measured before building anything

**Date** 2026-08-07 · **Verdict: GO**, with one caveat that is already informative.

## Why gate first

The pre-registration flagged one obstacle for Arm B (5 fps vs lip coupling at tens of milliseconds)
but not the more basic one: **ASD needs a resolvable face**, and this corpus is 360 equirect where
people can be far from the microphone. Re-extracting frames and standing up a model is a day's work;
measuring whether faces exist at all is minutes. So it was measured first.

## Measurement

Two steps, both on the 8 speech movers, using the detector already in the pipeline
(Grounding-DINO, unchanged) so nothing new had to be installed.

**1. Person-box size**, from the persisted candidates. Frames are 1920x960.

| | px |
|---|--:|
| candidate box height, median | 264 |
| p90 | 512 |
| max | 640 |

A crude "face is ~1/7 of body height" heuristic gives ~38 px, which would have been **marginal to
hopeless** — TalkNet-family models use 112x112 face crops and want roughly >=50 px of real face.

**2. Actual face size**, by re-running the same detector with a face prompt on sampled frames. The
heuristic was pessimistic:

| | px |
|---|--:|
| face-box height, median | **63** |
| p75 | 102 |
| p90 | 308 |
| max | 941 |
| **fraction >= 50 px** | **0.61** |

Per segment, median face height:

| segment | med face px |
|---|--:|
| fold4_room23_mix007_1022 | 106 |
| fold3_room6_mix006_295 | 75 |
| fold3_room21_mix017_147 | 67 |
| fold3_room6_mix004_995 | 63 |
| fold3_room6_mix006_450 | 61 |
| fold3_room6_mix003_2428 | 49 |
| **fold3_room4_mix001_540** | **46** |
| **fold3_room4_mix001_645** | **44** |

## Reading

**GO.** 61% of detected faces clear the usable threshold, and six of eight segments have a median
face at or above ~49 px. Arm B is worth building.

**The caveat is the interesting part.** The two segments with the smallest faces, 44 and 46 px, are
`fold3_room4_mix001_645` and `_540` — **the same two segments where the detector drift loses the
correct person entirely** (recall 0.370 vs 0.667/0.815, `E5_DETECTOR_DRIFT.md`), and the same two
where top-1 sits at 163° with an oracle of 58°. That is one consistent story rather than three
coincidences: in that clip the people are simply far away and small, which makes detection
unreliable, the candidate set incomplete, and now ASD least likely to help.

So Arm B should be expected to help **least exactly where the paper's error is worst.** That is a
prediction, recorded here before the run, in the same spirit as the E4-AV and E5-A pre-registrations.

## Caveats on the measurement itself

- The 941 px maximum is not a face; the "a human face. a head." prompt fires on large regions in
  some frames. Medians and quantiles are the meaningful statistics here, not the max.
- Face detection was sampled at 3 frames per segment, not exhaustively — enough for a feasibility
  decision, not a result.
- "Detected face" is not the same as "the *correct* person's face"; this measures whether faces are
  resolvable at all, which is the gate. Whether the *right* one is resolvable is what Arm B tests.

## Still owed before Arm B is evidence

Frames must be re-extracted at ~25 fps for these 8 segments. At the deployed 5 fps, lip motion is
undersampled by roughly 5x and any ASD score would be measuring noise — E4-AV already lost partly to
this, and repeating the mistake with a heavier model would prove nothing.
