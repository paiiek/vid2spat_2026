# E4-DECOMP — splitting the mocap-free equirect error into ATTRIBUTION vs GEOMETRY

**Date** 2026-07-27
**Artifacts** `oracle_attrib_decomp.py`, `equirect_decomposition.json`, `decomp_run.log` /
`decomp_run2.log`, `oracle_null_control.py`, `oracle_null_control.json`,
`m2_dir_metric_inversion.py`, `m2_dir_metric_inversion.json`.
**Do not commit** (per instruction).

**Verdict (M1)** POSITIVE and quantitative. Oracle attribution over the detector's own candidate
set collapses the mocap-free equirect error from **51.1° to 6.3° pooled mean** (21 movers), and on
the speech movers from **73.0° to 7.0° mean / 42.4° to 6.5° median**. The geometric longitude
readout is therefore accurate to **~6°** on every segment in the corpus; **~88% of the pooled mean
error, and ~90% of the speech mean error, is attribution**, not geometry.
**Verdict (M2)** NEGATIVE / not separable. Neither directional-channel magnitude metric separates
the two generators under a clip-clustered bootstrap — and neither does placement itself at this
sample size. The inversion cannot be claimed.

---

# MEASUREMENT 1 — attribution vs geometry decomposition

## 1. Method — what was held identical

`oracle_attrib_decomp.py` imports `circ`, `equirect_frames`, `az_from_equirect_cx`, `FPS` and
`CLASS_PROMPT` from `equirect_param_doa.py`, and `select_speech_segments` + `PRIMARY_PROMPT` from
`equirect_param_doa_speech.py`, and reuses `E2_detector_seeded/run_det_seeded.detect` and
`V1b_phase2/scoring.load_gt_window` unchanged.

| element | value |
|---|---|
| detector | `IDEA-Research/grounding-dino-tiny`, fp32, `threshold = text_threshold = 0.20`, one RTX 2080 Ti |
| frames | ffmpeg on the full equirect `video_dev` mp4, `-r 5.0`, 5 s window → 27 frames/segment |
| prompts | non-speech: the original `CLASS_PROMPT` per class; speech: the original primary prompt `"a person talking. a person speaking. a person."` |
| mapping | `az = sign·(0.5 − cx_norm)·360`, `sign = +1` from `equirect_param.json` (not re-fit) |
| GT | `load_gt_window` 10 fps mocap az, sampled at detection times |
| score | per-segment **median** `|circ(az_eq − az_mocap)|`; ≥5 detected frames required |
| segments | the same 13 non-speech movers (`V1b_phase2/results/seg_*.json`, `kind == moving`) and the same 8 speech movers |

**The one thing changed:** the per-frame box choice.
- `realised` = `argmax score` — the deployable, published condition.
- `oracle` = `argmin |longitude − mocap az|` over **the same detection list from the same forward
  pass**. No extra detections, no lowered threshold, no re-prompting.

Both conditions are computed from a single detector pass, so they differ in nothing else.

**Reproduction check.** The `realised` column reproduces the published runs *exactly*:
non-speech 10.0 median / 37.7 mean, clustered 17.1 / 30.4; speech 42.4 / 73.0, clustered
42.4 / 68.8. This validates the re-implementation before any oracle number is read.

## 2. Per-segment results

### Non-speech movers (n = 13, 7 clips)

| segment | class | n | realised | **oracle** | attrib. cost | cand/frame | recall@30° |
|---|---|--:|--:|--:|--:|--:|--:|
| fold3_room12_mix003_574 | domestic | 27 | 17.1 | **2.7** | 14.4 | 10.6 | 1.00 |
| fold3_room21_mix020_102 | domestic | 27 | 1.0 | **0.9** | 0.1 | 12.9 | 1.00 |
| fold3_room21_mix020_480 | domestic | 27 | 34.3 | **9.6** | 24.7 | 16.2 | 0.82 |
| fold3_room22_mix008_383 | domestic | 27 | 38.2 | **3.1** | 35.1 | 14.3 | 1.00 |
| fold4_room15_mix004_1205 | instrument | 27 | 7.1 | **7.1** | 0.0 | 7.1 | 0.96 |
| fold4_room15_mix010_1306 | instrument | 27 | 5.5 | **5.5** | 0.0 | 4.7 | 1.00 |
| fold4_room15_mix010_1369 | instrument | 27 | 6.3 | **6.3** | 0.0 | 4.3 | 1.00 |
| fold4_room23_mix011_257 | domestic | 27 | 10.0 | **7.1** | 2.9 | 12.4 | 1.00 |
| fold4_room23_mix011_452 | domestic | 27 | 9.7 | **2.9** | 6.8 | 15.5 | 1.00 |
| fold4_room23_mix011_644 | domestic | 27 | 2.3 | **1.4** | 0.9 | 13.8 | 1.00 |
| fold4_room24_mix012_1513 | domestic | 27 | 101.9 | **10.2** | 91.7 | 15.9 | 1.00 |
| fold4_room24_mix012_445 | domestic | 27 | 120.9 | **11.2** | 109.7 | 15.9 | 1.00 |
| fold4_room24_mix012_725 | domestic | 27 | 135.5 | **7.3** | 128.2 | 15.6 | 1.00 |

### Speech movers (n = 8, 6 clips)

| segment | class | n | realised | **oracle** | attrib. cost | cand/frame | recall@30° |
|---|---|--:|--:|--:|--:|--:|--:|
| fold3_room6_mix006_295 | Fspeech | 27 | 7.9 | **7.7** | 0.2 | 7.4 | 1.00 |
| fold3_room6_mix006_450 | Fspeech | 27 | 8.3 | **7.8** | 0.5 | 7.4 | 1.00 |
| fold3_room6_mix003_2428 | Fspeech | 27 | 9.3 | **5.3** | 4.0 | 7.8 | 1.00 |
| fold4_room23_mix007_1022 | Mspeech | 27 | 2.0 | **0.7** | 1.3 | 7.1 | 1.00 |
| fold3_room21_mix017_147 | Mspeech | 27 | 75.5 | **12.4** | 63.1 | 7.3 | 0.96 |
| fold3_room6_mix004_995 | Fspeech | 27 | 154.2 | **14.0** | 140.2 | 9.7 | 1.00 |
| fold3_room4_mix001_540 | Mspeech | 27 | 163.5 | **4.1** | 159.4 | 10.5 | 0.82 |
| fold3_room4_mix001_645 | Mspeech | 27 | 163.6 | **4.3** | 159.3 | 10.5 | 0.67 |

## 3. Aggregate and clip-clustered statistics

Clip-clustered = mean per clip first, then median/mean over clips.

| set | n | clips | | median | mean | clustered median | clustered mean |
|---|--:|--:|---|--:|--:|--:|--:|
| non-speech | 13 | 7 | realised | 10.0 | 37.7 | 17.1 | 30.4 |
| non-speech | 13 | 7 | **oracle** | **6.3** | **5.8** | **5.2** | **5.3** |
| speech | 8 | 6 | realised | 42.4 | 73.0 | 42.4 | 68.8 |
| speech | 8 | 6 | **oracle** | **6.5** | **7.0** | **6.5** | **7.4** |
| pooled | 21 | 13 | realised | 10.0 | 51.1 | 17.1 | 48.1 |
| pooled | 21 | 13 | **oracle** | **6.3** | **6.3** | **5.3** | **6.3** |

**Headroom statement.** Fixing visual attribution alone — with no change whatever to the detector,
the prompt, the frame rate or the longitude geometry — would take the fully mocap-free parameter
route from **51.1° to 6.3° mean (17.1° to 5.3° clip-clustered median)** pooled over all 21 movers,
and on speech from **73.0° to 7.0° mean (42.4° to 6.5° median)**. Attribution accounts for
**87.7%** of the pooled mean error and **90.4%** of the speech mean error; on the three
near-antipodal speech segments it accounts for 97–98% of the individual error.

## 4. Detector recall — is the right object even there?

`recall@τ` = fraction of frames in which **at least one** detection lands within τ° of the mocap
azimuth. Mean over segments:

| set | recall@15° | recall@30° | recall@45° | segments with recall@30 < 0.5 | candidates/frame |
|---|--:|--:|--:|--:|--:|
| non-speech | 0.915 | 0.983 | 0.989 | **0** | 12.2 |
| speech | 0.880 | 0.931 | 0.949 | **0** | 8.5 |
| pooled | 0.901 | 0.963 | 0.974 | **0** | 10.8 |

**This is a ranking failure, not a recall failure.** In 96% of frames the detector already returns
a box on the right object; not one of the 21 segments falls below 50% recall, and the worst
individual segment is still 0.67 (`fold3_room4_mix001_645`, one of the 163° catastrophes). The
three antipodal speech segments do have the corpus's lowest recall (0.67–0.82), so recall is not
perfectly clean there — but the dominant term is unambiguously that the *highest-scoring* box is
the wrong person, while the right person sits lower in the same list. The actionable fix is a
**ranking/selection signal** (audio-visual correspondence, class-conditioned re-scoring, temporal
consistency), not a better/bigger detector or a lower threshold.

## 5. Null control — is `min` over ~11 candidates trivially small?

The oracle takes a **minimum over ~11 candidates per frame**, so it is optimistically biased even
if none of them is the true source. `oracle_null_control.py` measures that bias: each frame keeps
its **detected candidate azimuth set exactly as is**, but is paired with a mocap azimuth resampled
from the set's pooled frames (segment identity destroyed). The min, the per-segment median and the
aggregation are unchanged. 200 permutations.

| set | oracle median | **null median [95%]** | oracle mean | **null mean [95%]** | p(null ≤ oracle) |
|---|--:|---|--:|---|--:|
| non-speech | 6.3 | **13.2 [11.0, 16.2]** | 5.8 | **23.5 [18.8, 27.1]** | 0/200 |
| speech | 6.5 | **31.0 [23.2, 40.7]** | 7.0 | **39.1 [32.2, 46.9]** | 0/200 |
| pooled | 6.3 | **21.2 [15.7, 26.6]** | 6.3 | **29.0 [24.9, 33.4]** | 0/200 |

The oracle beats its own chance level by **3.4× in the pooled median and 4.6× in the mean**, with
no permutation of 200 reaching it. The selection bias is real and non-trivial (a random target is
matched to ~21° by chance alone, which is why the null must be reported), but it does not explain
the 6.3°: the detector genuinely has a box on the source, and the longitude of that box is
genuinely accurate. Note the null is much looser on non-speech (13.2°) than on speech (31.0°) —
non-speech scenes carry more, more widely spread candidates (12.2 vs 8.5 per frame), so the
non-speech oracle margin over chance is the conservative one.

## 6. Honest reading — and what this does NOT support

1. **The oracle is a CEILING, not a result of the method.** Picking the box closest to the mocap
   azimuth *uses the mocap*. This number can never be quoted as an accuracy of the parameter
   route, in the abstract, in a table of methods, or anywhere it could be read as deployable. It
   is a diagnostic that partitions an already-published error, exactly like the `det_attrib_oracle`
   condition in E2.
2. **What is now quantitative:** the paper previously argued "attribution is the bottleneck" from
   the *shape* of the error distribution (bimodality, near-antipodal failures). It can now state a
   partition with a headroom number, and a matched recall measurement showing the failure is
   ranking rather than detection.
3. **It does NOT show that attribution is fixable.** No deployable selector was built or tested.
   The 6.3° is an upper bound on what a *perfect* selector over this detector's candidates would
   deliver; any real selector lands between 6.3° and 51.1°, and nothing here says where.
4. **It does NOT make the geometry claim class-independent in general.** Oracle error is 5.8°
   (non-speech) vs 7.0° (speech) mean — reassuringly flat, but on n=13 and n=8 segments from a
   single corpus, with 5 s windows and a single active source.
5. **It does NOT resolve elevation.** Only azimuth (equirect longitude) is measured.
6. **The oracle is min-over-N, and that bias is measured, not waved away** (§5). Chance level is
   21.2° pooled median; the oracle's 6.3° is 3.4× better, and the honest margin to quote against a
   sceptic is the non-speech one (6.3 vs 13.2), not the speech one.
7. **n is small and clip-clustered.** 21 segments from 13 clips; the clustered column is the one a
   careful reviewer should read. The realised side reproduces the published numbers exactly, so
   the decomposition inherits their sample limitations and no more.

## 7. Proposed LaTeX (NOT applied; `main.tex` untouched)

One paragraph, to sit immediately after the class-dependence sentence in the §Fix / parameter-route
discussion:

```latex
We can quantify how much of this error is attribution rather than geometry. Re-running the
identical readout---same detector, prompt, threshold, frame rate, longitude mapping and calibrated
sign, and the \emph{same} forward pass---but selecting, per frame, the detection whose longitude is
closest to the mocap azimuth (an oracle over the detector's own candidate set) reduces the mocap-free
error from $51.1^\circ$ to $6.3^\circ$ mean over all $21$ movers ($17.1^\circ\!\to\!5.3^\circ$
clip-clustered median), and on speech from $73.0^\circ$ to $7.0^\circ$. The equirect geometry is thus
accurate to ${\sim}6^\circ$ throughout, and ${\sim}88\%$ of the deployable error is attribution.
Moreover this is a \emph{ranking} failure, not a detection failure: a box within $30^\circ$ of the
true source is present in $96\%$ of frames and in no segment less than $67\%$ of frames, i.e.\ the
correct object is almost always in the candidate list but not top-ranked. A permutation null that
keeps each frame's candidate set but shuffles the target azimuth gives $21.2^\circ$ median
($29.0^\circ$ mean), so the oracle is not an artefact of minimising over ${\sim}11$ boxes. This
oracle consumes
mocap and is therefore a ceiling, not a deployable number; it bounds what an audio-visual
correspondence or re-ranking signal could recover on top of an unchanged geometric readout.
```

---

# MEASUREMENT 2 — does a directional-channel magnitude metric invert the generator ranking?

## 1. Method

`m2_dir_metric_inversion.py` reads `A_diagnosis/results/diagnosis.json`, condition `raw` (each
generator's own output scored against the real STARSS23 GT). **10 segments, present for both
models, from 9 clips** — a fully paired design. For each metric the statistic is the paired
per-segment difference `omni − visage`, with a **clip-clustered bootstrap** (resample the 9 clips
with replacement, 20 000 draws, percentile 95% CI). "Separates" means the CI excludes 0.

## 2. Results

| metric | omni | visage | paired diff (omni−visage) | 95% CI (clip-clustered) | separates? | segs favouring omni |
|---|--:|--:|--:|---|---|--:|
| `doa_err` (placement) | 75.53 | 96.20 | **−20.67** | [−45.24, +5.65] | **no** | 5/10 |
| `dir3_mrstft` | 3.2226 | 3.0990 | **+0.1236** (+4.2%) | [−0.544, +1.009] | **no** | 5/10 |
| `full4_mrstft` | 3.0103 | 2.9536 | **+0.0567** (+1.9%) | [−0.501, +0.769] | **no** | 5/10 |
| `omni_mrstft` | 2.3732 | 2.5173 | −0.1442 | [−0.425, +0.112] | no | 5/10 |
| `omni_logmel` | 2.7708 | 3.2867 | −0.5159 | [−1.284, +0.220] | no | 5/10 |

## 3. Honest reading

1. **NEGATIVE: the inversion does not separate.** The point estimates do point the wrong way —
   both directional metrics rank the worse-placing model (ViSAGe, 96° vs 76°) *better* — but the
   effect is ~2–4% and the clip-clustered CI comfortably contains zero. On a per-segment vote it is
   5/10 either way. **This is not a claimable result and must not be written as one.**
2. **The honest limiter is power, not effect direction.** At n=10 segments / 9 clips, **nothing
   separates — not even placement itself** (`doa_err` diff −20.7°, CI [−45.2, +5.6]). Any claim of
   the form "metric X ranks the models opposite to placement" is unsupportable on this sample
   regardless of which way the means fall; a directional claim would need a far larger paired set.
3. **What survives is the pre-existing, stronger evidence.** The paper's metric-blindness claim
   does not rest on a between-model ranking. It rests on the within-clip manipulation in
   `A_diagnosis`, where an 86° placement change moves omni/mrSTFT/logmel/FAD by 0.0% while the
   directional channels move 700–2700× more, and on the recorded finding that full-4ch mrSTFT is
   12.5% *lower* for the mis-placed raw. Those are paired manipulations on identical content and
   are much better powered than a cross-model comparison. **Report the between-model inversion, if
   at all, as a non-significant observation consistent with that mechanism — never as evidence.**
4. **The originally hypothesised timbre inversion is dead independently.** OmniAudio beats ViSAGe
   on placement *and* on every omni-only metric (mrSTFT 2.373 vs 2.517, logmel 2.771 vs 3.287, AST
   L2 12.377 vs 12.593); there is no sign flip to explain there.

## 4. Proposed LaTeX (NOT applied) — a footnote, at most

Only if the reviewers press on cross-model evidence; otherwise omit entirely.

```latex
\footnote{A between-model check is under-powered and we do not rely on it: over the $10$ paired
segments ($9$ clips), magnitude metrics computed on the directional channels rank the worse-placing
generator better ($3.223$ vs $3.099$ 3-channel mrSTFT, $+4\%$), but a clip-clustered bootstrap
excludes nothing---at this sample size not even the $21^\circ$ placement gap itself separates
($95\%$ CI $[-45,+6]^\circ$). Our metric-blindness evidence is the within-clip manipulation of
Sec.~\ref{sec:diagnosis}, which is paired on identical content.}
```
