# E4-SPEECH — the mocap-free equirect readout, run on SPEECH movers

**Date** 2026-07-27
**Purpose** The paper's fully-mocap-free equirect number (10.0° median AzMAE, n=13) is measured on
10 DomesticSounds + 3 MusicalInstrument movers and contains **zero speech**, while speech is ~80% of
STARSS23 (`planning/FIX_EQUIRECT_CLASS_DEPENDENCE_2026-07-27.md`). This run measures the *same*
readout on speech movers so the paper can own its class dependence with its own numbers.
**Verdict** CONFIRMED and quantified. Speech movers: **42.4° median / 73.0° mean (n=8)**, vs
**10.0° / 37.7° (n=13)** for the non-speech movers. Clip-clustered: **42.4 / 68.8** vs **17.1 / 30.4**.
The degradation is driven entirely by **attribution failures** (the detector locks onto the wrong
person, three segments land at 154–164°, i.e. near-antipodal), not by degraded localisation — which
is exactly the paper's stated bottleneck.

Artifacts: `equirect_param_doa_speech.py`, `equirect_param_speech.json`, `e4_speech_run.log`.

---

## 1. Method — what was held identical

The speech run is `equirect_param_doa_speech.py`, which imports `circ`, `equirect_frames`,
`az_from_equirect_cx` and `FPS` **directly from `equirect_param_doa.py`** and reuses
`E2_detector_seeded/run_det_seeded.detect` and `V1b_phase2/scoring.load_gt_window` unchanged.
Held identical:

| element | value (identical to the original run) |
|---|---|
| detector | `IDEA-Research/grounding-dino-tiny`, HF `AutoModelForZeroShotObjectDetection`, **fp32** (no `.half()`, no autocast — the original used none), `threshold = text_threshold = 0.20` |
| box choice | highest-score detection per frame, `cx = (x0+x2)/2 / width` |
| frames | `ffmpeg` on the **full equirect** `video_dev` mp4, `-r 5.0`, window = 5.0 s → 27 frames/segment (identical count to the original 13) |
| mapping | `az = sign·(0.5 − cx_norm)·360` |
| sign | **+1, taken from `equirect_param.json`** — *not* re-fit on speech (re-fitting would reintroduce a mocap dependence and break comparability) |
| GT | `load_gt_window` 10 fps mocap az, sampled at detection times |
| score | per-segment **median** `|circ(az_eq − az_mocap)|` |
| min detections | ≥5 (all 8 segments returned 27/27) |
| selection | `V1b_phase2/pick_windows.py`: single-source inventory, `az_span ≥ 30°`, `dur_s ≥ 5 s`, video present, best 5 s sub-window by max azimuth excursion under the 60° cap |
| GPU | one RTX 2080 Ti |

**The one thing changed:** the class filter, from the continuous-dominant set
`{domestic, music, instrument}` to `{FemaleSpeech, MaleSpeech}`.

Two notes on selection fidelity, stated because they are the only places a reader could object:

- `pick_windows.py` as checked in also imposes `cap_per_clip=2` and a top-8 cap. The **original 13
  do not obey either** (fold4_room23_mix011 and fold4_room24_mix012 contribute 3 segments each), so
  the run that produced them used the criteria without the caps. The speech run likewise applies no
  cap. This is verified: replaying the uncapped criteria over the inventory reproduces 12 of the 13
  original tags exactly; the 13th (`fold3_room21_mix020_102`) comes from a segment with `az_span`
  27, i.e. the original threshold was marginally looser than 30. Using 25 instead of 30 for speech
  yields the **same 8 segments**, so this detail does not affect the speech result.
- **n = 8 is everything the corpus yields _under these criteria_**, not a cap. Under the identical
  criteria (single-source inventory, **segment** `az_span >= 30`, >=5 s, video present) STARSS23
  contains exactly 8 single-source speech movers with video (4 FemaleSpeech, 4 MaleSpeech, 6 clips).
  No segment was dropped for any reason. Runtime was ~2 min; there was no reason to cap.

  **CORRECTION 2026-08-14 — the unqualified reading of this bullet is false.** The 43-window
  "entire qualifying mover population" run (`equirect_param_all.json`) uses the C4-consistent
  **window** span filter (>=20), which is not the same quantity, and it qualifies **9** speech
  windows at a **7.9** deg median. Neither filter is a subset of the other; the five windows they
  share score identically, so this is a population difference, not a method difference. The paper
  was corrected accordingly on 2026-08-14 (`main.tex`, commit `c12baef`) and now states the
  criterion inline. Full analysis: `planning/SPEECH_POPULATION_DIVERGENCE_2026-08-09.md`.

### Prompt

The original convention is a class-specific list of visual instantiations ending in a generic
person fallback (`"a vacuum cleaner. an appliance. a machine. a person."`). The speech prompt,
**fixed before any result was seen**, is a single string used for both speech classes:

> **`"a person talking. a person speaking. a person."`**

It is deliberately *not* gendered, so the F/M split reflects only the audio class, not the prompt.
As a guard against the "you chose a bad prompt" objection, the whole run was **repeated** with
gendered prompts (`"a woman talking. a woman. a person."` / `"a man talking. a man. a person."`).
Pooled result moves from 42.4 → **42.2** median (73.0 → 70.8 mean). The prompt is not what is
driving the number. Both variants are in `equirect_param_speech.json`; no other prompt was tried.

## 2. Per-segment results (speech, primary prompt)

| segment | clip | class | n | GT az span | **AzMAE_geo** | (gendered prompt) |
|---|---|---|--:|--:|--:|--:|
| fold3_room6_mix006_295 | fold3_room6_mix006 | FemaleSpeech | 27 | 131.0 | **7.9** | 7.9 |
| fold3_room6_mix006_450 | fold3_room6_mix006 | FemaleSpeech | 27 | 60.0 | **8.3** | 8.3 |
| fold3_room6_mix003_2428 | fold3_room6_mix003 | FemaleSpeech | 27 | 60.0 | **9.3** | 8.2 |
| fold4_room23_mix007_1022 | fold4_room23_mix007 | MaleSpeech | 27 | 34.0 | **2.0** | 2.1 |
| fold3_room21_mix017_147 | fold3_room21_mix017 | MaleSpeech | 27 | 3.0 | **75.5** | 76.2 |
| fold3_room6_mix004_995 | fold3_room6_mix004 | FemaleSpeech | 27 | 49.0 | **154.2** | 137.0 |
| fold3_room4_mix001_540 | fold3_room4_mix001 | MaleSpeech | 27 | 3.0 | **163.5** | 163.5 |
| fold3_room4_mix001_645 | fold3_room4_mix001 | MaleSpeech | 27 | 4.0 | **163.6** | 163.6 |

The distribution is **bimodal, not degraded**: four segments at 2–9° (as good as the best non-speech
segments) and three at 154–164° — near-antipodal, i.e. the detector confidently returned *a* person
who is not the talker, on the far side of the 360 panorama. This is attribution failure, and it is
the same failure mode as the original set's three `fold4_room24_mix012` catastrophes (102/121/136°),
only far more frequent because a speech scene contains several equally person-shaped candidates.

## 3. Pooled, per-class and clip-clustered statistics

Clip-clustered = mean per clip first, then median/mean over clips.

| set | n | clips | median | mean | **clustered median** | **clustered mean** |
|---|--:|--:|--:|--:|--:|--:|
| **non-speech (original 13)** | 13 | 7 | **10.0** | 37.7 | **17.1** | 30.4 |
| **speech (new)** | 8 | 6 | **42.4** | 73.0 | **42.4** | 68.8 |
| — FemaleSpeech | 4 | 3 | 8.8 | 44.9 | 9.3 | 57.2 |
| — MaleSpeech | 4 | 3 | 119.5 | 101.2 | 75.5 | 80.4 |
| all movers pooled | 21 | 13 | 10.0 | 51.1 | 17.1 | 48.1 |

The clustered recomputation of the original 13 reproduces the independently reported 17.1 median,
confirming the two sets are computed on the same footing.

## 4. Honest reading

1. **The class dependence is real and large.** Median AzMAE goes 10.0 → 42.4 (clustered 17.1 →
   42.4) when the identical, unmodified readout is pointed at speech. The paper's headline
   mocap-free number is an upper bound conditional on successful visual attribution, and this run
   measures the gap rather than describing it.
2. **The mechanism is attribution, not geometry.** Half the speech segments are 2–9°, i.e. when the
   detector picks the right person the equirect longitude readout is as accurate as on
   vacuum cleaners. The failures are ~180° errors — a categorically different error than "noisy
   localisation". This *supports* the paper's thesis that visual attribution is the residual
   bottleneck; it is a strengthening result, not a concession.
3. **Do not over-read the F/M split.** F 8.8 vs M 119.5 median with n=4 each is not a finding — it
   is three bad segments landing on one side. Note that it points the *opposite* way from the
   sister project's corpus-wide teacher diagnostic (F 72.1 / M 39.0 over 560/301 windows), which is
   the expected behaviour of an n=4 statistic. **Report F and M separately for transparency but
   claim nothing about which is harder.** The pooled speech number is the claimable quantity.
4. **The magnitude is consistent with the independent corpus-wide measurement.** The sister
   project's ~60° median over 1075 windows / 25 clips and this 42.4° over 8 hand-selected
   *moving, single-source* segments are the same story at different sample sizes; the selection
   here requires a single active source and a clean 5 s moving window, which is easier than the
   corpus-wide condition.
5. **n=8 is the honest ceiling here.** It is the entire qualifying population, not a sample. The
   claim it supports is "the readout degrades sharply on speech, driven by antipodal attribution
   errors", not a precise speech accuracy figure.

## 5. Proposed §Fix text (LaTeX) — NOT applied; `main.tex` untouched

Replace the existing class-dependence sentence with a version that reports the measurement:

```latex
Because the readout is attribution-limited, it is also \emph{class-dependent}, and we measure this
rather than assume it: re-running the identical pipeline (same detector, prompt convention,
frame rate, longitude mapping and calibrated sign) on all $8$ single-source \emph{speech} movers
STARSS23 affords gives $42.4^\circ$ median AzMAE, versus $10.0^\circ$ on the $13$ domestic-sounds and
musical-instrument movers. The degradation is not gradual: half the speech segments still score
$2$--$9^\circ$, while three land at $154$--$164^\circ$, i.e.\ the detector confidently grounds the
wrong person on the far side of the panorama. The parameter route is therefore accurate wherever
visual attribution succeeds, and attribution---not the geometry---is what must be fixed.
```

Table row (add a second row to the equirect block; a clip-clustered column is optional but
recommended since the segments come from only 7 and 6 clips respectively):

```latex
\begin{tabular}{lccc}
\toprule
mocap-free equirect readout & $n$ & median & mean \\
\midrule
non-speech movers (domestic, instrument) & 13 & \textbf{10.0} & 37.7 \\
speech movers (female, male)             &  8 & \textbf{42.4} & 73.0 \\
\bottomrule
\end{tabular}
```

If space allows, footnote the clip-clustered pair, since it is the statistic a careful reviewer
will ask for: *"clustering by clip (7 and 6 clips) gives 17.1 and 42.4 median."*

Also recommended, now that the number exists: change the **abstract** and **intro** from
"10° median" to **"10° median on non-speech movers (42° on speech)"** or at minimum
"10° median on non-speech movers". With the speech row measured, leaving the abstract unqualified
is no longer defensible.
