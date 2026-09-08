# E4-AV — a training-free audio-visual SYNCHRONY re-ranker does not recover the attribution gap

**Date:** 2026-08-04  **Status:** **NEGATIVE, pre-registered, and robust to the obvious rescues.**
Together with E4-R (geometric rules) this closes the training-free half of the attribution
question.

> ⚠️ **Added 2026-08-07 — do not cross-read this table against the paper.** The numbers below use a
> per-segment frame **mean**; the deployed run, E4-R, RESCALE and `paper/main.tex` all use a frame
> **median**, which on this right-skewed distribution runs 2–3° lower. So the column labelled
> "top-1 (deployed)" is **not** the deployed number (the paper's 43-window figure is 8.3° median,
> not 11.7°); it is a re-derived frame-mean baseline. **The conclusion here is unaffected** — all
> three columns use the same aggregation, so the ordering cannot flip — but quote this result
> *relationally* only. Full derivation: `E4_STATISTIC_RECONCILIATION_2026-08-07.md`.

## Question

E4-R showed no mocap-free *geometric* rule beats the detector's top-1, and concluded the residual
needs a signal that knows which object is *sounding*. This tests the cheapest such signal that
needs no new model and no training:

> a sounding object's **visual motion** should be temporally correlated with the **audio envelope**;
> a wall, a sofa or a silent bystander should not be.

## Method (`av_sync_rerank.py`)

Detect (Grounding-DINO, same prompts/threshold/fps as the deployed run) → link detections across
frames into tracks by gated nearest-centre (equirect wrap handled) → per-track visual motion =
mean |grayscale frame difference| inside the box → audio envelope = short-time RMS of the **W
(omni)** channel → track score = Pearson r(motion, envelope) → select the best-scoring track and
read its longitude through the **same fixed** pixel→azimuth map. Frames without the chosen track
fall back to top-1, so the method can only differ where it has an opinion.

**Non-circularity:** uses audio *content/timing* only. The W channel carries no direction, so the
azimuth being predicted can never leak in. No mocap, no per-scene calibration, no training, one
fixed linking constant applied to every class.

**Pre-registered expectation** (written into the script header before running): should help most
on footsteps and domestic appliances, least on speech. If it helps everywhere equally, be
suspicious; if it helps nowhere, report that the AV lever is weaker than the oracle gap suggests.

## Result — n=43 movers, AzMAE (median / mean °)

| group | n | top-1 (deployed) | **AV-sync** | oracle (ceiling) |
|---|--:|--:|--:|--:|
| pooled | 43 | **11.7 / 29.8** | 39.2 / 53.8 | 5.9 / 7.1 |
| footsteps | 19 | 9.4 / 13.8 | 14.7 / 39.2 | 5.7 / 7.5 |
| object | 15 | 44.4 / 56.1 | 69.9 / 74.8 | 7.7 / 7.2 |
| speech | 9 | 8.3 / 19.9 | 24.6 / 49.7 | 5.0 / 6.1 |

**Worse than top-1 in every group.** The pre-registered expectation is falsified: it does not help
footsteps, and the class pattern predicted did not appear.

## The result survives the three obvious rescues

1. **"It helps on some segments."** It is better on 13/43 and worse on 30/43 — worse than a coin
   flip, not a win being hidden by aggregation.
2. **"The synchrony score is right but the selection gate is wrong."** Restricting to the 7
   segments where the chosen track's synchrony was strong (r ≥ 0.5) does **not** rescue it: AV
   beats top-1 in only 3 of 7, and the median error there is *worse* (41.0 → 55.7°).
3. **"The score just needs a threshold."** The correlation between a segment's synchrony score
   and its resulting error is **+0.288** — higher synchrony goes with *higher* error. The cue is
   not merely weak; on this data it is slightly anti-predictive, so no threshold on it helps.

## Honest scope — what is NOT shown

This falsifies **one cheap instantiation** of audio-visual correspondence, not the idea. Specific
weaknesses of this instantiation, stated so nobody over-reads the negative:
- 5 fps is coarse for synchrony; onset-level coupling lives at tens of milliseconds.
- Box-level pixel difference conflates the object's motion with global camera/scene motion.
- The motion feature uses the track's mean box rather than the per-frame box.
- A *learned* audio-visual embedding (ImageBind-class) is untested here and remains the open lever.

## Paper impact

Strengthens the E4-R sentence from "no geometric rule works" to the sharper, twice-measured claim:
**neither a geometric prior nor a training-free audio-visual synchrony cue recovers any of the
attribution gap, so closing it requires a learned audio-visual correspondence.** That converts the
paper's future-work gesture into a bounded, evidenced statement — and it keeps the oracle honest
as a ceiling rather than a promise.
