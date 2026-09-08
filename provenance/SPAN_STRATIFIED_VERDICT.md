# Span-stratified re-analysis — verdict (2026-08-09)

Answers NEXT TASK 1 of `planning/RESUME_2026-08-08.md`: is "only 15 movers" a **data limit** or an
artefact of the hardcoded `MOVE_SPAN = 20.0` cut in `select_windows.py:41`?

Script `span_stratified.py` · data `results/span_stratified.json` · all CIs are 95% cluster
bootstrap (B=10000) over the 67 (clip,source) sources.

## Verdict: the lead is **half dead**. n cannot be raised; one new result falls out of it.

The RESUME's own kill-criterion was "if spans cluster near 0 and >>20 with nothing between, the
lead dies". That is close to what the data shows.

**A. The distribution has a mass atom at zero and a floor-bound tail.**

| span | windows | sources |
|---|---|---|
| exactly 0 | 93 (60%) | 50 |
| 0 < s < 5 | 33 | 15 |
| 5 ≤ s < 20 | 15 | 12 |
| 20 ≤ s < 45 | 8 | 6 |
| s ≥ 45 | 7 | 6 |

Median span over all 156 is **0.0°**; the 80th percentile is 4°. Spans are quantised to the 1°
DOA-label grid and 19 of the 63 nonzero windows sit at exactly 1°. So the "continuum" between 0 and
20 is almost entirely **1–4°, far below the 15–20° reverberant DoA floor the paper already
concedes** — those windows are not weak movers, they are statics with label jitter. Replacing the
binary split by a regression over all 156 therefore does **not** buy real n; it buys 48 windows that
carry no trajectory information.

**B. Confirmed quantitatively: the slope has no leverage outside the 15.** Fitting the
scale-free span-expansion slope (`est_span = k · gt_span`, no intercept) over the 63 nonzero
windows gives ViSAGe **3.75× [2.82, 5.38]**, OmniAudio **4.95× [3.68, 7.07]** — but least squares
weights each window by span², and the 15 windows with span ≥ 20 carry **93.7% of the leverage**.
The nonzero-only fit and the all-156 fit are numerically identical (zero-span rows contribute
nothing to either sum). Widening the window set does not widen the evidence base. Same story for the
median ratio, which is pure floor noise until a span floor is imposed: 16.4×/29.0× at s≥1,
4.7×/6.3× at s≥5, 3.0×/5.3× at s≥20.

**So: do not rewrite the moving/static analysis as continuous, and do not claim n=156 for anything
trajectory-shaped.** W3 in `planning/SUBMISSION_ASSESSMENT_2026-08-05.md` ("small-n on its most
interesting axis") stands as written. This closes the lead.

## What survives, and it is worth using

**C. Placement error is independent of motion (new, cluster-robust, n=156/67).**
Raw AzMAE by span bin — flat within overlapping CIs across a 0→60° span range:

| span bin | n win / n src | ViSAGe AzMAE | OmniAudio AzMAE |
|---|---|---|---|
| = 0 | 93 / 50 | 96.5 [85.0, 107.8] | 62.8 [55.1, 71.5] |
| 0 < s < 5 | 33 / 15 | 97.7 [56.1, 122.9] | 56.5 [38.4, 68.1] |
| 5 ≤ s < 20 | 15 / 12 | 86.9 [63.1, 113.5] | 63.7 [45.3, 83.2] |
| 20 ≤ s < 45 | 8 / 6 | 89.3 [72.6, 115.1] | 67.4 [51.9, 82.6] |
| s ≥ 45 | 7 / 6 | 92.2 [57.7, 121.9] | 73.3 [58.1, 85.0] |

corr(true span, AzMAE) = **−0.03 [−0.20, 0.11]** (ViSAGe), **+0.10 [−0.06, 0.22]** (OmniAudio).

This is a defence, not a new claim: it says the mis-placement magnitude is not an artefact of the
mover subset, so the **placement** result rests on all 156 windows / 67 sources, and the n=15
exposure is confined to the **trajectory-shape** metric alone. That is exactly the reply W3 needs,
and it costs one sentence.

**D. Two clean numbers for the same sentence, if space ever appears.** On the 93 windows whose
source truly does not move, the generators still sweep a decoded azimuth span of
**130° [109, 150]** (ViSAGe) and **178° [155, 201]** (OmniAudio); and corr(true span, decoded span)
is **0.09 [−0.12, 0.29]** / **0.06 [−0.12, 0.22]** — the decoded span carries no information about
the true one. Both are span-atom results, so they are immune to the n=15 problem.

## Recommended action (B11 length budget is still the binding constraint)

1. Add **one sentence** to Limitations/W3 from result C. No table, no figure — the paper is already
   2× over on length and `SUBMISSION_ASSESSMENT_2026-08-05.md §5.3` says explicitly: do not add
   evidence.
2. Do **not** restructure the moving/static analysis. Keep `MOVE_SPAN = 20.0`; it is now a
   *justified* cut (everything between 1° and 5° is below the reverb floor), not an arbitrary one —
   which is itself the better answer to a reviewer who attacks the threshold.
3. Park C and D here as reviewer-rebuttal ammunition. They are computed, cluster-robust and
   reproducible from this script; they do not need to be in the 4 pages.
