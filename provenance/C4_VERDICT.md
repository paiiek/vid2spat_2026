# C4 — Scale up the STARSS23 mocap benchmark (n=12 spike → n=50) — VERDICT

**Date:** 2026-07-18
**Milestone:** Convert the two-model motion-blindness finding from a **spike (n=12)** into a
**benchmark** with a larger, balanced segment set and proper confidence intervals. This directly
answers the paper's #1 remaining limitation ("small n"). Same pipeline, same mocap GT, same
energy-weighted metrics, same re-steer fix as V1b Phase-2 (ViSAGe) and V1c (OmniAudio) — only n grows.

## GATE CALL: **STRONG POSITIVE — the effect HOLDS and TIGHTENS at scale; nothing places correctly**

At the full n, **both raw generators still fail to place the source** (raw AzMAE far above the
~15–20° reverb floor for every one of the 11 sources), the **oracle re-steer is still near-perfect
(~0.4° moving / ~0.03° static)**, and the **deployable predicted re-steer still recovers gross
placement** (~14–16° moving / ~5–8° static). The larger n **narrows the CIs** and the numbers sit
squarely on top of the n=12 spike. The one nuance that only appears at scale (a handful of OmniAudio
static windows near the floor) is a **front-bias coincidence, not placement** (§5). Adversarially
checked and reported.

---

## 1. Final n + selection criteria (and the hard ceiling)

**Final set: 50 windows = 13 moving + 37 static, across 11 sources / 6 rooms / 3 continuous classes
(domestic / instrument / music). Both generators completed all 50 (0 failures).** The 12 seed
windows are a byte-identical subset.

**Selection:** exhaustive over the video-available STARSS23 subset. Criteria (per V1b guidance):
continuous-dominant classes {domestic, music, instrument}, single active source, dur ≥ 5 s; one best
5 s window per inventory segment (largest az-excursion sub-window, span-capped at 60° so a fixed-yaw
110° FoV crop keeps the source in frame for ViSAGe; OmniAudio is native-360 but reuses the same
window for parity). `kind = moving` if window az-span ≥ 20° else `static`.

> # ⛔ SUPERSEDED 2026-08-01 — THE "HARD CEILING" PARAGRAPH BELOW IS WRONG. DO NOT QUOTE IT.
> It was measured while `video_dev.zip` was **still downloading** (the transfer log ends mid-stream
> at 38%; this verdict was written 14 h later, before the download finished on 2026-07-20 22:29).
> `select_windows.py` reads availability dynamically, so it was never buggy — it simply ran against
> a half-extracted directory, and the resulting number got written down as a property of the dataset.
>
> **Actual, re-measured 2026-08-01 with all 156 videos on disk (0 truncated):**
> | | claimed below | actual |
> |---|---:|---:|
> | video-available clips | 11 | **148** |
> | inventory segments on a video-available clip | 150 | **3,422** / 3,581 |
> | continuous windows | 50 | **156** |
> | distinct sources (clusters) | 11 | **67** |
> | rooms | 6 | **13** |
>
> The nested-structure and cluster-robust reasoning below is still methodologically correct and is
> retained; only the *magnitude* of the nesting changes. Movers remain the real scarcity
> (13 → 15 under the continuous-class filter; 47 across all classes).
> **Source of truth for the rescale: `planning/RESCALE_2026-08-01.md`.**
> Paragraph kept, not deleted, for retraction hygiene.
>
> **The rescaled run completed 2026-08-01 16:44 (156/156 both generators, 0 failures) and the
> gate call above is UNCHANGED.** Raw AzMAE per-window at n=156: ViSAGe 90.7 (moving) / 95.7
> (static), OmniAudio 70.2 / 61.4 — still 3–6× the ~15–20° reverb floor. Oracle re-steer 0.40°
> (moving) / 0.02° (static) on both models; predicted 15.6/5.4 and 13.4/5.4. Span-compression
> 3.53× / 5.96×. The 12 seed windows reproduce byte-identically (visage_raw moving 99.96°,
> oracle 0.40°), so the 6× larger source pool did not disturb the original measurement.
> **Deviation to note honestly:** the headline raw band widens from the previously quoted
> 68–92° to **61–96°** (ViSAGe static above, OmniAudio static below). Direction, magnitude and
> ordering of every conclusion are unchanged; `paper/main.tex` now quotes 65–95° per-source.

**⚠️ HARD CEILING (measured, the single most important caveat).** The local STARSS23 `video_dev`
holds **only 11 clips = 11 distinct (clip, source) physical sources across 6 rooms**. The inventory's
3,581 single-source segments live on 168 clips, but only **150** fall on a video-available clip and
only **50** are continuous-dominant with dur ≥ 5 s — and those 50 come from just **11 sources**. So
scaling n from 12 → 50 adds **more temporal windows of the same 11 sources, not new scenes**: the 12
seed windows already covered all 11 sources. Consequently:
- The 50 windows are **nested within 11 sources** → we report **both** a per-window bootstrap CI
  **and** a cluster-robust (per-source) CI, and treat the **per-source mean as the conservative
  headline**. The naive per-window n overstates the effective sample size.
- More scene diversity would require the full STARSS23 release (or another 360° mocap dataset) —
  flagged as future work, NOT achievable from local data.

**Static skew is real, not a design choice:** continuous *solo* moments in these recordings are
mostly near-stationary (only 13 of 50 windows have az-span ≥ 20°). Movers are capped at 13; statics
are the cleanest test of absolute-placement blindness (zero motion confound) so the skew is benign.

## 2. Method (identical to the spike, only n grows)

Reused wholesale — **no harness rebuilt**: V1b Phase-2 crop+SAM2+ViSAGe+re-steer+scoring
(`run_segment.py`, `scoring.py`) and V1c OmniAudio native-360 gen + both-ordering decode + re-steer
(`run_omniaudio.sh`, `score_omniaudio.py`). ViSAGe on GPU0, OmniAudio on GPU1, in parallel. Seed 0
main table; multi-seed extension in §6. All 50 cached outputs scored with the identical
energy-weighted / high-energy AzMAE, span-compression, and sign-resolved r.

**CIs:** 95% percentile bootstrap (B=10 000) per-window; **cluster bootstrap** resampling the 11
sources; **per-source** = mean of the 11 source-window-means, bootstrapped over sources.

## 3. Headline aggregate at scale (AzMAE°, energy-weighted / high-energy; [95% CI])

| | ViSAGe raw | OmniAudio raw | ViSAGe pred | Omni pred | ViSAGe orac | Omni orac |
|---|---:|---:|---:|---:|---:|---:|
| **MOVING** per-window (n=13) | **94.9** [75.6, 115.2] | **71.4** [58.1, 85.1] | 16.0 [10.7, 22.5] | 14.2 [9.7, 19.5] | **0.40** [0.31, 0.50] | **0.41** [0.33, 0.50] |
| **MOVING** per-source (7 src) | **92.0** [69.0, 117.9] | **68.3** [52.9, 83.8] | 17.6 | 14.7 | 0.40 | 0.41 |
| **STATIC** per-window (n=37) | 112.6 [95.1, 129.8]ᵃ | **67.8** [58.7, 76.7] | 4.9 [3.7, 6.2] | 4.7 [3.6, 6.0] | 0.03 | 0.03 |
| **STATIC** per-source (9 src) | **88.8** [64.1, 115.0]ᵃ | **77.8** [64.1, 91.9] | 7.6 | 7.3 | 0.04 | 0.04 |

ᵃ The per-window static ViSAGe mean (112.6°) is **inflated by pseudo-replication**: two sources
contribute 27 of the 37 static windows (`room15_mix003` 8 windows @159°, `room15_mix010` 19 windows
@121°). The **per-source mean 88.8°** is the honest number (matches the spike's 86.6°). Every one of
the 9 static sources fails: per-source ViSAGe range **39.7–159.2°**, OmniAudio **47.9–105.6°** — all
far above the ~15–20° floor.

**Raw span-compression (movers):** ViSAGe 3.0×, OmniAudio over-spins (both incoherent, matching the
spike). **Cleanest single test — circular corr of raw energy-weighted azimuth vs true azimuth over
all 50 windows: OmniAudio +0.36, ViSAGe −0.12** (placement would be ≈ +1.0). Neither generator
places the source.

## 4. Does the effect hold vs n=12? (side-by-side)

| quantity | n=12 spike | n=50 scaled | verdict |
|---|---:|---:|---|
| MOVING ViSAGe raw | 100.0 | **94.9** [75.6, 115.2] | holds (CI covers 100) |
| MOVING OmniAudio raw | 73.8 | **71.4** [58.1, 85.1] | holds |
| MOVING ViSAGe / Omni predicted | 15.2 / 13.2 | **16.0 / 14.2** | holds |
| MOVING oracle (both) | 0.4 | **0.40 / 0.41** | identical |
| STATIC ViSAGe raw (per-source) | 86.6 | **88.8** [64.1, 115.0] | holds |
| STATIC OmniAudio raw (per-source) | 77.2 | **77.8** [64.1, 91.9] | identical |
| STATIC predicted (per-window) | 9.0 | **4.9 / 4.7** | **improves** (more well-tracked near-front static sources at scale) |

**Everything holds; CIs tighten; the only movement is static predicted improving** (the deployable
fix looks *better* at scale because the enlarged static set contains more SAM2-well-tracked sources —
a point in the fix's favour, reported as such).

## 5. The one scale-only nuance (adversarially resolved): OmniAudio front-bias ≠ placement

At n=50, **7 OmniAudio static windows land < 30° AzMAE** (min 17.7°), which looks like placement.
It is **not**: all 7 are the same source (`room15_mix010`, true az ≈ 19°) plus `room15_mix004`
(true az ≈ 33°), and OmniAudio's estimated azimuth for them is **≈ 0° (front-center)** — the small
error is only because the source happens to sit near front, not because OmniAudio tracked it.
Across all static windows OmniAudio's estimated azimuth is **mean −7°, std 83°, range [−165°, 116°]**
while true az spans [−72°, 177°] → a weak **front-bias** (global corr +0.36), not source placement.
No source-level aggregate for either model is anywhere near the reverb floor. **The failure holds.**

## 6. Multi-seed extension (raw placement is not seed variance, at scale)

Extends V1d (5 seeds × 6 segs) to a **12-window / 10-source subset (6 moving + 6 static), 3 seeds
{0,1,2}** per generator — **72 raw runs total (36 per model)**. Seed 0 reused from disk; seeds 1–2
regenerated (ViSAGe re-inference on the cached crop+SAM2 track; OmniAudio re-sampled with `OMNI_SEED`).

| model | kind | raw AzMAE mean ± std over seeds | every run (18 runs) in |
|---|---|---:|---:|
| ViSAGe | moving | **87.7 ± 35.1°** | [41.9, 150.9] |
| ViSAGe | static | **91.7 ± 43.1°** | [40.1, 168.0] |
| OmniAudio | moving | **67.8 ± 14.8°** | [38.0, 108.4] |
| OmniAudio | static | **65.6 ± 10.4°** | [47.9, 105.6] |

**Every single one of the 72 runs is ≥ 38°** — 2–8× the ~15–20° reverb floor. No seed of either
generator ever places the source. ViSAGe is the more variable sampler (σ ~35–43°), OmniAudio's
diffusion is tighter (σ ~10–15°), but the **floor of all runs (38°) sits far above any success
threshold**, so the failure is intrinsic, not a lucky/unlucky seed. (Combined with V1d's 5-seed
evidence, raw placement failure is now confirmed over up to 8 seeds and 12 windows.)

## 7. Honest caveats

- **Scene ceiling (the big one):** 11 sources / 6 rooms is the local maximum; n=50 tightens the
  per-window estimate but the **independent unit is 11 sources**. Per-source CIs are the honest
  headline; per-window CIs overstate n. Cross-scene generalisation needs more data (future work).
- **Static/moving skew** (37/13): intrinsic to continuous solo moments; movers exhausted at 13.
- **Pseudo-replication:** two static sources supply 27/37 static windows — hence per-source reporting.
- **Single seed-0 main table**, 5 s windows, energy-weighted (respects the 15–20° reverb floor);
  multi-seed (§6) confirms robustness on a 12-window / 10-source subset.
- **OmniAudio channel-order** ambiguity handled exactly as V1c (per-window best of two orderings;
  conclusion robust to it). **Mocap points the ViSAGe crop** (not the scored DoA), as in Phase-2.

## 8. Bottom line for the paper

The two-model motion-blindness result **survives scaling**: on the full video-available STARSS23
subset (50 windows / 11 sources / 6 rooms), **raw ViSAGe and OmniAudio both fail to place the source**
(per-source raw AzMAE ~68–92°, decorrelated from true azimuth), the **training-free geometric re-steer
along the true trajectory is near-perfect (~0.4°)**, and the **deployable SAM2-predicted re-steer
recovers gross placement to ~5–16°**. The benchmark table (`results_table_scaled.tex`) upgrades the
paper from n=12 to n=50 with cluster-robust CIs. The honest limitation shifts from "small n" to
"few independent scenes (11 sources)" — a data-availability bound, not a weakness of the effect.

## Files
- `select_windows.py` → `results/selected_windows_c4.json` (+ overwrote V1b `selected_windows.json`
  superset; seed-12 backup in `results/selected_windows_seed12_backup.json`)
- `run_visage_batch.sh` / `run_omni_batch.sh` (GPU0/GPU1 parallel) ; per-tag logs in `logs/`
- `aggregate_c4.py` → `results/aggregate_c4.json`, `results/per_window_c4.json`
- `make_master_table.py` → `results/results_table_scaled.{json,tex}` (paper adopts this)
- `make_fig_c4.py` → `figs/c4_scaled_benchmark.png`
- `multiseed.py` → `results/multiseed_c4.json` (+ `multiseed/foa_visage`, `multiseed/foa_omni`)
- ViSAGe per-window results in `V1b_phase2/results/seg_*.json`; OmniAudio in `V1c_omniaudio/results/seg_*.json`
