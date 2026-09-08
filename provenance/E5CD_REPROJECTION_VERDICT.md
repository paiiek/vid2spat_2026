# E5-C/D — perspective re-projection does not rescue either re-ranker, and shows why

**Date** 2026-08-07 · **Status** **NEGATIVE**, and it converts the previous negatives from
"did not work" into a diagnosis: on this data TalkNet has **no usable signal**, and its track
ranking is decided by noise.

## Result — 8 speech movers, 25 fps, per-segment frame median

| rule | median | mean |
|---|--:|--:|
| top-1 (detector score) | **41.8** | 74.1 |
| ASD on rectilinear crops (E5-C) | **93.3** | 92.7 |
| ImageBind on rectilinear crops (E5-D) | **45.0** | 66.9 |
| oracle | 3.8 | 5.5 |

ASD-reproj 2 better / 5 worse; IB-reproj 3 better / 5 worse. For reference, E5-B (equirect crops)
gave ASD **63.0**, and E5-A's speech subgroup gave ImageBind **52.5**.

Re-projection moves ImageBind a little in the right direction (52.5 → 45.0 on speech) and ASD a lot
in the wrong one (63.0 → 93.3). **Neither beats naive top-1.**

## The premise was measured, and it was wrong

The reason to try re-projection was that both models are perspective-trained while the crops were
equirect — the domain shift the paper documents for Sonic4D (~26.6° on an in-distribution crop vs
~80° native 360). `e5c_distortion_probe.py` tested that premise instead of assuming it:

| | value |
|---|--:|
| pooled \|elevation\| of detected faces, median | **8.2°** |
| p90 / max | 23.2° / 35.2° |
| equirect stretch 1/cos(el), median | **1.01×** |
| p90 / max | 1.09× / 1.22× |

These faces sit essentially on the equator. **There is ~1% of geometric distortion to correct.**
The E5-B verdict's attribution to equirect distortion was therefore wrong and has been corrected in
place; what survives of "domain shift" is resolution and framing (median face 63 px, 33 px in the
two worst segments), which no re-projection fixes.

Verified directly rather than argued: for a representative face, the equirect crop and the
rectilinear render correlate at **0.964** with a mean absolute difference of **6.4/255 (2.5%)**.
The re-projection is behaving as near-identity, exactly as the distortion measurement predicts.

## So why did ASD move 63.0 → 93.3 on a 2.5% pixel change?

Because the ranking it produces is not robust. `e5c_margin_probe.py` scored every track under both
crop paths:

| segment | eq best / 2nd (margin) | reproj best / 2nd (margin) | |
|---|--:|--:|---|
| fold3_room6_mix003_2428 | −1.28 / −1.55 (**0.27**) | −1.30 / −1.42 (**0.13**) | **FLIPPED** |
| fold3_room6_mix006_295 | −1.16 / −1.89 (0.73) | −1.30 / −1.34 (**0.04**) | **FLIPPED** |
| fold4_room23_mix007_1022 | −1.74 / −1.89 (0.15) | −1.62 / −1.88 (0.26) | |
| fold3_room6_mix006_450 | −1.43 / −1.64 (0.21) | −1.26 / −1.78 (0.52) | |
| (four others) | margins 0.83–1.42 | 0.89–1.81 | |

**Selection flipped on 2 of 8 segments**, and both flips are exactly where the top-two margin is
smallest (0.13 and 0.04). One flip alone (4.1° → 110.7°) moves the pooled median with n=8.

Together with two facts already on record — ASD re-picks the detector's own top-1 on **74–93% of
frames in 6 of 8 segments**, and **no track in any segment clears TalkNet's speaking threshold**
(all logits −3.3 to −1.2) — the reading is not "ASD is worse than top-1". It is that **TalkNet is
not identifying a speaker here at all**, and its inter-track ordering is noise that a 2.5%
perturbation reorders.

## A second framing hypothesis, also tested and also wrong

Before the margin probe, the degradation was attributed to framing: TalkNet's window is offset
0.4·bs *downward* (y from centre−bs to centre+1.8·bs) to include chin and neck, while the first
re-projection was centred symmetrically on the box. The re-projection was corrected to aim the
virtual camera 0.4·bs lower, reproducing their geometry in angle.

**It changed essentially nothing** (93.3 median either way; two segments moved by ≤1.5°). Framing
was not the cause either. Recorded because it was a real hypothesis, tested, and refuted.

## Status of the attribution question

| family | configuration | result |
|---|---|---|
| geometric rules | circular median, densest cluster, smoothest track | 68–96° vs top-1 10.0° |
| training-free synchrony | motion vs audio envelope | worse in every class, anti-predictive |
| learned generic embedding | ImageBind, equirect crops | 73.0 vs 9.9 |
| | ImageBind, rectilinear crops | 45.0 vs 41.8 (speech) |
| task-specific ASD | TalkNet, equirect crops | 63.0 vs 41.8 |
| | TalkNet, rectilinear crops | 93.3 vs 41.8, ranking unstable |

Four families, six configurations, and the oracle still sits at 3.8–6.3°: the correct candidate is
present and none of these rules finds it.

## What is still NOT shown

- **Resolution was never addressed.** Every arm ran on faces of median 63 px. Nothing here tests a
  model at a resolution it was trained for, and re-projection cannot add detail that is not there.
- **No arm was trained or fine-tuned on this data.** All six configurations are off-the-shelf.
- **The tracker may discard the correct face** before scoring: only 2–6 tracks survive the fixed
  `MIN_TRACK=0.30` filter, which was never tuned.
- One track is chosen per 5 s segment, so a speaker change inside a window cannot be represented.
