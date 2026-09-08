# V1b Phase-2 — ViSAGe on real STARSS23 vs independent mocap DoA — VERDICT

**Date:** 2026-07-18
**Milestone:** THE core non-circular experiment. Run ViSAGe on real STARSS23 360° clips and
score raw ViSAGe vs geometric re-steer against **independent optical-mocap DoA GT** (not the
yw_sam2 tracker that feeds the re-steer). This converts the 4-clip wild spike into a paper result.

## GATE CALL: **STRONG POSITIVE (the negative result on ViSAGe reproduces and de-circularises)**

On real STARSS23 mocap GT, **raw ViSAGe does not place the moving source**: energy-weighted
azimuth error **≈100° (moving, n=8) and ≈86° (static, n=4)**, with a **3.1× over-spun** azimuth
span (incoherent-spin failure, not clean flatline). The training-free geometric re-steer of
ViSAGe's own omni content along the **oracle mocap** DoA fixes it to **AzMAE 0.4°, r 1.0**; along
the **predicted SAM2** DoA it fixes gross placement to **AzMAE ~15° (moving) / 9° (static)** — a
**6–10× reduction** — with fine trajectory tracking limited by the visual tracker. The motion-
blindness thesis holds on tracker-independent GT and is **not** the Week-3 NO-GO condition.

---

## 1. ⚠️ Yaw-alignment finding (the Phase-2 analogue of the channel-order check)

**Measured, not assumed.** The equirect↔mocap frame relation was pinned three independent ways
and written to `calib.json`:

**`az_world = -lon`, `el_world = +lat`, offset `LON0 = 0`** — i.e. equirect **center column =
front**; **left in the image = +az = left in the world** (az sign = **−1** in the internal
`az = az_sign·lon + lon0` convention); elevation up = image up.

1. **Static loudspeaker-music** (`fold3_room22_mix007`, mocap az=−19°, i.e. 19° right-of-front):
   of the four sign/offset hypotheses drawn on the equirect frame, the **sign−, offset 0** marker
   lands exactly on the TV/loudspeaker unit right-of-centre; the sign+ marker lands on empty rug.
2. **Static domestic** (`fold4_room23_mix010`, az=48° left-of-front): the sign−, offset-0 marker
   lands on the circular floor fan (the domestic source). Consistent sign across both.
3. **Quantitative, object-ID-free:** on a moving segment, SAM2's vision-derived azimuth vs mocap
   azimuth is **corr +0.958, MAE 8.2°, spans 44.4° vs 44.0°** (a wrong sign would give −0.96).

**Bug found and fixed during this check:** the perspective-crop camera's `pitch` parameter lives
in sphere-lat space, not world-el — pointing a crop with `pitch=el` looked at the *ceiling*. A
`camera_yaw_pitch_for(az,el)` helper (`yaw=lon(az)`, `pitch=−lat(el)`) now derives camera params
from world DoA; a 3000-sample round-trip (`equirect_geom.py` self-test) confirms a crop pointed at
`(az,el)` reads `(az,el)` at its centre for the measured calibration. Had this shipped silently it
would have mirrored azimuth and flipped elevation on every crop — poisoning the whole experiment.

## 2. Method (de-circularised)

- **GT** = STARSS23 optical-mocap metadata az/el (100 ms frames), scored energy-weighted /
  high-energy-frame per the Phase-1 recipe. Convention: decoder az == mocap az directly, **no
  negation** (Phase-1 confirmed; re-encode uses the same AmbiX frame → no sign anywhere).
- **Window:** ViSAGe caps the source at `max_source_length=20` CLIP frames @4fps = **5.0 s**, so
  each window is 5 s; for movers we scan the segment for the 5 s sub-window of largest az excursion
  (capped ≤60° so a fixed-yaw 110° FoV keeps the source in frame). n = **8 moving + 4 static**,
  across 9 clips / 5 rooms, classes music/instrument/domestic (continuous-dominant).
- **Crop:** own equirect→perspective sampler (cv2.remap over the calibrated camera model — the
  SAME model maps SAM2 pixels back to world az/el, so no hidden convention). Fixed yaw/pitch =
  window mean mocap az/el (mocap only *points* the camera; the scored DoA never comes from it).
- **raw ViSAGe:** crop → ViSAGe (energy map = 7×7 Gaussian on the **SAM2 track** of the crop) →
  FOA → intensity-vector DoA. Also run under the **mocap** energy map (exactly-correct conditioning)
  as a robustness control.
- **predicted re-steer (the fix, deployable):** re-encode ViSAGe's W (omni/timbre) along the
  **SAM2-predicted** world DoA. SAM2 is seeded from the mocap-projected box on frame 0 only, then
  propagates vision-only (tracked 50/50 frames on every segment).
- **oracle re-steer (ceiling):** re-encode W along the **mocap** DoA.
- Scoring/convention validated end-to-end on synthetic FOA before any real run (correct-encode
  r=0.9998/AzMAE 0.25°; flat span-comp 0; reversed r_rawframe −0.9997; resteer(flat) r=0.9997).

## 3. Results — per segment (high-energy AzMAE°, r, energy-weighted point error dAzPt°)

`raw` = raw ViSAGe (SAM2 cond); `pred` = predicted re-steer; `orac` = oracle re-steer. span° in ().

| segment | class | gtspan | raw AzMAE | raw span | pred AzMAE | pred r | orac AzMAE | orac r |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fold4_room24_mix012_445 | domestic(vac) | 48 | **127.7** | 168 | 8.1 | +0.99 | 0.3 | 1.00 |
| fold4_room24_mix012_725 | domestic(vac) | 56 | **114.6** | 204 | 7.7 | +0.93 | 0.4 | 1.00 |
| fold3_room12_mix003_574 | domestic(vac) | 42 | **106.3** | 28 | 9.5 | +0.92 | 0.2 | 1.00 |
| fold4_room15_mix010_1306 | instrument | 19 | **150.9** | 44 | 5.4 | +0.82 | 0.8 | 0.98 |
| fold4_room15_mix004_1205 | instrument | 42 | **50.1** | 108 | 9.6 | +0.67 | 0.6 | 1.00 |
| fold3_room22_mix008_383 | domestic | 56 | **77.2** | 179 | 42.9 | +0.08 | 0.4 | 1.00 |
| fold3_room21_mix020_480 | domestic | 36 | **72.6** | 139 | 17.7 | −0.84 | 0.2 | 1.00 |
| fold4_room23_mix011_452 | domestic | 32 | **100.2** | 170 | 20.6 | −0.79 | 0.4 | 1.00 |
| *static* fold4_room15_mix003_1872 | instrument | 2 | **165.5** | — | 2.4 | — | 0.0 | — |
| *static* fold4_room23_mix010_73 | domestic | 0 | **77.8** | — | 9.7 | — | 0.0 | — |
| *static* fold4_room15_mix001_17 | instrument | 1 | **63.0** | — | 13.7 | — | 0.0 | — |
| *static* fold3_room22_mix007_738 | music | 0 | **40.1** | — | 10.3 | — | 0.0 | — |

## 4. Aggregate

| metric (energy-weighted / hi-energy) | raw ViSAGe | predicted re-steer | oracle re-steer |
|---|---:|---:|---:|
| **MOVING (n=8)** AzMAE mean / median | **100.0 / 103.2** | 15.2 / 9.6 | **0.4 / 0.4** |
| MOVING dAzPt (point) mean / median | 101.8 / 110.1 | 14.4 / 10.5 | 4.7 / 3.0 |
| MOVING az-span vs GT (span-comp) | **3.13× (over-spin)** | (tracker-limited) | 1.00× |
| MOVING tracking r mean / median | 0.5 / 0.6 † | 0.35 / 0.74 | **0.997 / 0.999** |
| **STATIC (n=4)** AzMAE mean / median | **86.6 / 70.4** | 9.0 / 10.0 | **0.0 / 0.0** |
| raw ViSAGe under **mocap** (exactly-correct) cond, AzMAE mean | **94.4** | — | — |

† The raw-ViSAGe r is **not** evidence of tracking: it is the sign-maximised `|r|` of a signal
that over-spins to 3.1× the true span with a 100° absolute offset. AzMAE/dAzPt and span-comp are
the unambiguous metrics — raw ViSAGe never places the source. Under the exactly-correct **mocap**
energy map the AzMAE is still ≈94° (mean), so the failure is not a bad-conditioning artefact.

## 5. Reading it — the three headline questions

**(a) Does raw ViSAGe fail on real mocap DoA the way it did on the 4 wild clips?**
**Yes, and more severely.** Wild-spike AzMAE was ~59°; on real STARSS23 mocap it is **~100° (moving)
/ ~87° (static)**. The failure mode is **incoherent over-spin** (span 3.1× GT), matching the spike's
"incoherent-spin, not flatline" characterisation. It fails even for **static** sources (≈87° off,
zero motion confound — the cleanest isolation of the absolute-placement failure) and even under the
**exactly-correct mocap energy map**. Because the oracle re-steer of ViSAGe's *own* W content tracks
perfectly, ViSAGe's timbre is fine — only its **spatial encoding** is wrong. This is the paper's
central claim, now on tracker-independent GT.

**(b) Does predicted-DoA re-steer beat it by a large margin?**
**Yes for placement, partially for fine trajectory.** Predicted (deployable, SAM2) re-steer cuts
absolute error **100°→15° (moving), 87°→9° (static)** — a 6–10× reduction, and on static/well-tracked
movers reaches AzMAE 2–10°. Fine trajectory correlation is **bimodal**: 5/8 movers r≥0.67 (up to
0.99 on the vacuum sweeps), but 3/8 low/negative (−0.84, −0.79, 0.08) — small-motion, low-elevation
floor sources (people/objects near the nadir) whose ~30–40° world sweep SAM2's centroid under-
resolves (predicted span ~2° vs GT ~35°). So the deployable pipeline's residual error has shifted
**from the generative model (catastrophic, ~100°) to the visual tracker (moderate)** — a much easier
problem where a better tracker directly helps.

**(c) How big is the predicted↔oracle gap?**
Placement: **~15° vs ~0.4° AzMAE**. Trajectory: **r 0.74 (median) vs 0.999**. The gap is entirely
**SAM2 tracker error** (the DoA re-encode is identical; only the trajectory source differs). Measured
directly on a well-tracked exemplar: SAM2-vs-mocap az MAE **8.2°**, corr 0.958 — consistent with the
~9° predicted-re-steer floor on those segments; the larger gaps are the under-tracked floor sources.

## 6. Honest caveats / adversarial checks

- **n is small** (8 moving + 4 static, 5 rooms) and windows are 5 s (ViSAGe's hard cap). Single
  stochastic ViSAGe sample (seed 0). The effect size (~100° vs ~0.4°) is large relative to n, but
  this is a spike, not a benchmark table.
- **Reverb floor:** Phase-1 established a ~15–20° per-frame decoder noise floor on real FOA. All
  scoring is energy-weighted / high-energy to respect it; the raw-ViSAGe error (~100°) is 5–7× that
  floor, and the oracle re-steer (0.4°) shows the metric itself is not floor-limited here.
- **Crop distribution shift:** ViSAGe was trained on normal-FoV video; it sees a 110° FoV perspective
  crop of an equirect (mild wide-angle look). This *could* contribute to its confusion — but the wild
  4-clip spike used native monocular video and failed the same way, and the mocap-cond control rules
  out bad conditioning, so the failure is intrinsic, not a crop artefact. Still worth a normal-FoV
  replication if a reviewer pushes.
- **Predicted re-steer r is bimodal** (§5b) — reported honestly, not hidden. The paper's fix claim
  should lead with the **oracle** (existence proof: the missing ingredient is the trajectory) and the
  **placement** improvement of the predicted variant, and be explicit that fine trajectory fidelity is
  tracker-bounded.
- **Mocap points the crop.** yaw/pitch = mean mocap az/el frames the shot (source stays visible); the
  scored DoA comes only from SAM2 pixels (predicted) or mocap (oracle), never from the pointing. A
  fully mocap-free deployment would need a detector to find the source first (orthogonal problem).
- **HF-audio identity** (Phase-1 caveat) unchanged: FOA is the HF `labhamlet/STARSS23` mirror; video
  is the authoritative Zenodo `video_dev.zip` (byte-exact, 4102871214 B). A byte-diff of one FOA clip
  vs Zenodo `foa_dev.zip` would fully close it.

## 7. Bottom line for the paper

The motion-blindness / mis-placement result **reproduces and strengthens** on real, independent
optical-mocap DoA: raw ViSAGe is ~100° off and over-spins; the training-free geometric re-steer with
the true trajectory is near-perfect (0.4°); the deployable SAM2-predicted re-steer recovers gross
placement 6–10× with tracker-bounded fine tracking. De-circularised (GT ≠ tracker input). **This is
the Week-3 GO result**, not the NO-GO (raw ViSAGe does not track).

## Files
- `equirect_geom.py` (calibrated camera model + self-test), `calib.json` (measured yaw/sign/el)
- `pick_windows.py`→`results/selected_windows.json`; `crop_render.py`, `track_sam2.py`,
  `resteer_world.py`, `scoring.py`, `run_segment.py`, `aggregate.py`, `test_synthetic.py`
- `calibrate_yaw.py` + `frames/calib/*.jpg` (the yaw-alignment evidence)
- `results/seg_*.json`, `results/aggregate.json`; `figs/*.png` (DoA-vs-time per window)
- Exemplars: `figs/fold4_room24_mix012_445.png` (raw over-spins 0→+230° while predicted tracks the
  −120→−65° vacuum sweep), `figs/fold4_room15_mix001_17.png` (static: raw wanders 0→−140° off a
  +48° source; oracle on GT; predicted flat at +34°).
